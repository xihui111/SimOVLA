"""Stdlib cumulative job budget; explicit-rate estimates are not provider bills."""
from __future__ import annotations
import argparse
import ast
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import time
import uuid


class BudgetExceeded(RuntimeError):
    pass


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def durable_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp-'+uuid.uuid4().hex)
    with temporary.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def load_accounting():
    source = Path(__file__).resolve().parents[1]/'src/flowvla_rl/interaction_accounting.py'
    spec = importlib.util.spec_from_file_location('_budget_interactions', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_state(path):
    path = Path(path)
    state = json.loads(path.read_text())
    signed = dict(state)
    expected = signed.pop('sha256')
    head = json.loads(Path(str(path)+'.head.json').read_text())
    if (digest(signed) != expected or state.get('schema_version') != 1
        or head != dict(session_id=state['session_id'], version=state['version'], sha256=expected)):
        raise ValueError('Budget state/high-water identity differs')
    if state['active'] is not None:
        # The caller that owns the live lock may read an active state; a new
        # supervisor must separately refuse it after acquiring that lock.
        pass
    return state


def verify_settlement(state):
    if not state['segments']:
        return
    segment = state['segments'][-1]
    try:
        receipt = json.loads(Path(segment['settlement_receipt']).read_text())
        if (receipt['session_id'] != state['session_id'] or receipt['token'] != segment['token']
            or receipt['segment_sha256'] != digest(segment)
            or receipt['measured_wall_at_seal_s'] > segment['charged_wall_s']):
            raise ValueError('Budget settlement receipt differs')
    except (OSError, ValueError, KeyError) as exc:
        raise ValueError('Unsealed budget segment needs reconciliation, not a zero reset') from exc


def last_option(command, name):
    values = []
    for i, value in enumerate(command):
        if value == name and i+1 < len(command):
            values.append(command[i+1])
        elif value.startswith(name+'='):
            values.append(value.split('=', 1)[1])
    return values[-1] if values else None


def training_arguments(command):
    """Parse the actual training helpers without importing Torch or CLI main."""
    index = next((i for i, value in enumerate(command) if Path(value).name == 'train_grpo_libero.py'), None)
    if index is None:
        return None, None
    source = Path(command[index]).resolve()
    repo = source.parents[1]
    scope = dict(argparse=argparse, Path=Path, os=os)
    protocol = repo/'src/flowvla_rl/experiment_protocol.py'
    exec(compile(protocol.read_text(), str(protocol), 'exec'), scope)
    nodes = [n for n in ast.parse(source.read_text()).body if isinstance(n, ast.FunctionDef)
             and n.name in {'parse_args', 'make_training_contract'}]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), scope)
    args = scope['parse_args'](command[index+1:])
    return args, scope['make_training_contract'](args)


def command_contract(command):
    return training_arguments(command)[1]


def resolve_reference(command, explicit=None):
    supplied = json.loads(Path(explicit).read_text()) if explicit else None
    parsed, _ = training_arguments(command)
    resume = parsed.resume if parsed is not None else last_option(command, '--resume')
    session = parsed.interaction_session if parsed is not None else last_option(command, '--interaction-session')
    if resume:
        reference = json.loads((Path(resume)/'checkpoint.json').read_text()).get('resource_budget')
    elif session:
        reference = json.loads(Path(session).read_text()).get('resource_budget')
    else:
        return supplied
    if not reference:
        raise ValueError('Prior wall/cost is untracked; reconcile it before adopting a cumulative budget')
    if supplied is not None and any(supplied[k] != reference[k] for k in ('session_id', 'session_path')):
        raise ValueError('Explicit budget conflicts with the checkpoint/session budget')
    return reference


def validate_limits(limits):
    for key in ('max_wall_s', 'max_cost_cny', 'reserve_s'):
        value = limits[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError('Invalid budget limit: '+key)
    if limits['max_wall_s'] <= 2*limits['reserve_s']:
        raise ValueError('Wall budget must exceed the shutdown reserve')
    for key in ('max_groups', 'max_episodes', 'max_steps'):
        if type(limits[key]) is not int or limits[key] <= 0:
            raise ValueError('Positive physical limit required: '+key)


class BudgetSession:
    def __init__(self, root, *, limits, rate, command, output, reference=None,
                 require_interactions=False, clock=time.monotonic):
        import fcntl
        entered = clock()
        validate_limits(limits)
        if rate is None or isinstance(rate, bool) or not math.isfinite(rate) or rate < 0:
            raise ValueError('An explicit nonnegative compute rate is required (0 for local unbilled tests)')
        self.clock, self.output, self.rate = clock, Path(output), float(rate)
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.contract = command_contract(command)
        if reference is None:
            self.path = self.root/(uuid.uuid4().hex+'.json')
        else:
            if not isinstance(reference, dict) or reference.get('schema_version') != 1:
                raise ValueError('Invalid budget reference')
            self.path = Path(reference['session_path']).resolve()
            if self.path.parent != self.root or not self.path.is_file():
                raise ValueError('Budget session cannot silently move or reset')
        self.lock = Path(str(self.path)+'.lock').open('a+')
        self.active_token = None
        self.pending_seal = False
        try:
            fcntl.flock(self.lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            if reference is None:
                self.state = dict(schema_version=1, session_id=self.path.stem, version=0,
                    limits=dict(limits), contract=self.contract, segments=[], active=None,
                    interaction_ledger=None, unknown_consumption=False, require_interactions=bool(require_interactions))
            else:
                self.state = load_state(self.path)
                if (self.state['session_id'] != reference['session_id']
                    or self.state['version'] < reference.get('minimum_version', 0)
                    or self.state['limits'] != limits or self.state['contract'] != self.contract
                    or self.state['require_interactions'] != bool(require_interactions)):
                    raise ValueError('Budget identity, frozen limits or training contract differs')
                if self.state['active'] is not None or self.state['unknown_consumption']:
                    raise ValueError('An unfinished/unknown budget segment needs reconciliation, not a zero reset')
                verify_settlement(self.state)
            self.prior_wall = sum(s['charged_wall_s'] for s in self.state['segments'])
            self.prior_cost = sum(s['charged_compute_cny'] for s in self.state['segments'])
            self.require_interactions = bool(require_interactions)
            now = entered
            self.ticket = dict(schema_version=1, session=self.reference(), limits=dict(limits),
                prior_wall_s=self.prior_wall, prior_cost_cny=self.prior_cost, rate_cny_per_hour=self.rate,
                started_monotonic=now, token=uuid.uuid4().hex,
                expected_interaction=self.state['interaction_ledger'],
                binding_path=str(self.output/'budget-interaction-session.json'),
                stop_path=str(self.output/'budget-stop.json'))
            self.guard = BudgetGuard(self.ticket, clock=clock)
            self.active_token = self.ticket['token']
            self.state['active'] = dict(token=self.active_token, started_monotonic=now,
                rate_cny_per_hour=self.rate, output=str(self.output))
            self._persist()
            self.ticket['session'] = self.reference()
            durable_json(self.output/'budget-session.json', self.reference())
            durable_json(self.output/'budget-ticket.json', self.ticket)
            self._check_interaction_history()
            self.guard.check()
        except BaseException:
            if self.active_token is not None:
                try:
                    self.finish(child_code=None, stop_reason='admission_refused', child_started=False)
                except BaseException:
                    pass  # Durable active state makes the next attempt fail closed.
            self.lock.close()
            raise

    def _persist(self):
        self.state['version'] += 1
        self.state.pop('sha256', None)
        self.state['sha256'] = digest(self.state)
        durable_json(self.path, self.state)
        durable_json(str(self.path)+'.head.json', dict(session_id=self.state['session_id'],
            version=self.state['version'], sha256=self.state['sha256']))

    def reference(self):
        return dict(schema_version=1, session_id=self.state['session_id'], session_path=str(self.path),
            minimum_version=self.state['version'])

    def _check_interaction_history(self):
        metadata = self.state['interaction_ledger']
        if metadata:
            accounting = load_accounting()
            path = Path(metadata['root'])/(metadata['ledger_id']+'.jsonl')
            _, summary = accounting._scan(path, anchor=metadata['anchor'])
            if (summary['prior_history_unknown'] or summary['integrity_error']
                    or summary['unfinished_segments'] or summary['unfinished_groups'] or summary['unfinished_episodes']):
                self.state['unknown_consumption'] = True
                raise ValueError('Unknown physical history cannot be counted as zero')
            counts = dict(groups=summary['groups_started'], episodes=summary['episodes_started'], steps=summary['control_step_requests'])
            for key, value in counts.items():
                if value > self.state['limits']['max_'+key]:
                    raise BudgetExceeded('Physical '+key+' budget is already exhausted')

    def finish(self, *, child_code, stop_reason=None, child_started=True, defer_seal=False):
        if self.active_token is None:
            return self.state
        binding = Path(self.ticket['binding_path'])
        if binding.is_file():
            try:
                metadata = json.loads(binding.read_text())
                accounting = load_accounting()
                path = Path(metadata['root'])/(metadata['ledger_id']+'.jsonl')
                _, summary = accounting._scan(path, anchor=metadata['anchor'])
                if summary['unfinished_segments'] or summary['unfinished_groups'] or summary['unfinished_episodes']:
                    self.state['unknown_consumption'] = True
                metadata['anchor'] = dict(seq=summary['last_seq'], sha256=summary['last_sha256'])
                self.state['interaction_ledger'] = metadata
                self.state['physical_usage'] = {key:summary[key] for key in
                    ('groups_started','episodes_started','control_step_requests','control_steps_confirmed','unconfirmed_step_requests')}
            except BaseException:
                self.state['unknown_consumption'] = True
        elif self.require_interactions and child_started:
            self.state['unknown_consumption'] = True
        elapsed = self.clock()-self.ticket['started_monotonic']
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError('Monotonic budget clock moved backwards')
        reserve = self.state['limits']['reserve_s']
        self.state['segments'].append(dict(token=self.active_token, wall_s=elapsed,
            rate_cny_per_hour=self.rate, estimated_compute_cny=elapsed*self.rate/3600,
            settlement_reserve_s=reserve, charged_wall_s=elapsed+reserve,
            charged_compute_cny=(elapsed+reserve)*self.rate/3600,
            settlement_receipt=str(self.output/'budget-settlement.json'),
            child_code=child_code, stop_reason=stop_reason, output=str(self.output)))
        self.state['active'] = None
        self._persist()
        self.active_token = None
        self.pending_seal = True
        if not defer_seal:
            self.finalize()
        return self.state

    def finalize(self):
        if not self.pending_seal:
            return
        segment = self.state['segments'][-1]
        elapsed = self.clock()-self.ticket['started_monotonic']
        if elapsed > segment['charged_wall_s']:
            self.state['unknown_consumption'] = True
            self._persist()
            raise BudgetExceeded('Final settlement exceeded its reserved window')
        durable_json(segment['settlement_receipt'], dict(session_id=self.state['session_id'],
            token=segment['token'], segment_sha256=digest(segment), measured_wall_at_seal_s=elapsed))
        self.pending_seal = False

    def close(self):
        self.lock.close()


class BudgetGuard:
    def __init__(self, ticket, *, clock=time.monotonic):
        validate_limits(ticket['limits'])
        for field in ('prior_wall_s', 'prior_cost_cny', 'rate_cny_per_hour', 'started_monotonic'):
            if not math.isfinite(ticket[field]) or ticket[field] < 0:
                raise ValueError('Invalid budget ticket number: '+field)
        self.ticket, self.clock = ticket, clock

    @classmethod
    def from_environment(cls):
        path = os.environ.get('SIMOVLA_BUDGET_TICKET')
        if not path:
            return None
        ticket = json.loads(Path(path).read_text())
        state = load_state(ticket['session']['session_path'])
        if (state['session_id'] != ticket['session']['session_id'] or not state['active']
            or state['active']['token'] != ticket['token'] or state['limits'] != ticket['limits']
            or state['active']['started_monotonic'] != ticket['started_monotonic']
            or state['active']['rate_cny_per_hour'] != ticket['rate_cny_per_hour']
            or sum(s['charged_wall_s'] for s in state['segments']) != ticket['prior_wall_s']
            or sum(s['charged_compute_cny'] for s in state['segments']) != ticket['prior_cost_cny']):
            raise ValueError('Invalid/expired budget ticket')
        return cls(ticket)

    def reference(self):
        return dict(self.ticket['session'])

    def remaining(self):
        elapsed = self.clock()-self.ticket['started_monotonic']
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError('Invalid monotonic budget elapsed time')
        limits = self.ticket['limits']
        wall = limits['max_wall_s']-self.ticket['prior_wall_s']-elapsed
        cost = limits['max_cost_cny']-self.ticket['prior_cost_cny']-elapsed*self.ticket['rate_cny_per_hour']/3600
        cost_seconds = cost*3600/self.ticket['rate_cny_per_hour'] if self.ticket['rate_cny_per_hour'] else math.inf
        return dict(wall_s=wall, cost_cny=cost, training_s=min(wall, cost_seconds)-2*limits['reserve_s'],
                    reason='cumulative_wall_limit' if wall <= cost_seconds else 'estimated_cost_limit')

    def check(self, kind=None, counts=None):
        remaining = self.remaining()
        reason = remaining['reason'] if remaining['training_s'] <= 0 else None
        if self.ticket['prior_cost_cny'] > self.ticket['limits']['max_cost_cny']:
            reason = 'estimated_cost_limit'
        if kind and counts is not None:
            key = {'group': 'groups', 'episode': 'episodes', 'step': 'steps'}[kind]
            if counts[key]+1 > self.ticket['limits']['max_'+key]:
                reason = 'physical_'+key+'_limit'
        if reason:
            durable_json(self.ticket['stop_path'], dict(reason=reason, counts=counts, remaining=remaining))
            raise BudgetExceeded(reason)

    def bind_interactions(self, metadata, summary):
        other_unclosed = any(not s['ended'] and sid != metadata['segment_id'] for sid, s in summary['segments'].items())
        if summary['prior_history_unknown'] or summary['integrity_error'] or not summary['high_water_verified'] or other_unclosed:
            raise ValueError('Budgeted interactions require known durable history')
        expected = self.ticket.get('expected_interaction')
        if expected:
            if (metadata['ledger_id'] != expected['ledger_id'] or metadata['root'] != expected['root']):
                raise ValueError('Cannot reset physical counts within an existing budget')
            path = Path(metadata['root'])/(metadata['ledger_id']+'.jsonl')
            load_accounting()._scan(path, anchor=expected['anchor'])
        durable_json(self.ticket['binding_path'], metadata)


def budget_summary(path):
    state = load_state(path)
    sealed = True
    try:
        verify_settlement(state)
    except ValueError:
        sealed = False
    measured = 0.
    estimated = 0.
    for segment in state['segments']:
        try:
            receipt = json.loads(Path(segment['settlement_receipt']).read_text())
            if receipt['segment_sha256'] != digest(segment):
                raise ValueError('Receipt differs')
            elapsed = receipt['measured_wall_at_seal_s']
            measured += elapsed
            estimated += elapsed*segment['rate_cny_per_hour']/3600
        except (OSError, ValueError, KeyError):
            sealed = False
    return dict(resource_budget=dict(schema_version=1, session_id=state['session_id'], session_path=str(Path(path).resolve())),
        measured_closed_wall_s=measured,
        estimated_closed_compute_cny=estimated,
        charged_wall_s=sum(s['charged_wall_s'] for s in state['segments']),
        charged_compute_cny=sum(s['charged_compute_cny'] for s in state['segments']),
        active=state['active'], consumption_complete=state['active'] is None and not state['unknown_consumption'] and sealed,
        limits=state['limits'], provider_bill_verified=False,
        basis='Measured through final output generation before receipt publication; final publication uses reserved quota. Active/unknown consumption is not zero')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Read a cumulative budget without importing a model')
    parser.add_argument('session', type=Path)
    print(json.dumps(budget_summary(parser.parse_args().session), indent=2))
