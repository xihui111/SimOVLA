"""Durable policy-interaction events across rollback/resume segments.

No training progress is restored from this journal. Confirmed env.step returns
and durable requests are separate; reset/settle and physics substeps are outside
this counter. A single POSIX writer lock protects each append-only hash chain.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import re
import uuid


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _durable_json(target, value):
    target = Path(target)
    temporary = target.with_name(target.name+'.tmp-'+uuid.uuid4().hex)
    with temporary.open('x', encoding='utf-8') as stream:
        json.dump(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, target)
    descriptor = os.open(target.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _scan(path, anchor=None, tolerant=False):
    header, segments, groups, episodes = None, {}, {}, {}
    seq, previous, anchored, error = 0, '0'*64, anchor is None, None
    watermark, watermark_matched = None, False
    try:
        watermark = json.loads(Path(str(path)+'.head.json').read_text())
        if (not isinstance(watermark, dict) or type(watermark.get('seq')) is not int or watermark['seq'] < 2
                or not re.fullmatch('[0-9a-f]{64}', watermark.get('sha256', ''))):
            raise ValueError('Invalid interaction high-water mark')
    except (OSError, ValueError, TypeError) as exc:
        if not tolerant:
            raise ValueError('Missing/invalid interaction high-water mark') from exc
        watermark = None
        error = 'Missing/invalid interaction high-water mark'
    with Path(path).open(encoding='utf-8') as stream:
        for raw in stream:
            try:
                row = json.loads(raw)
                digest = row.pop('sha256')
                if row['seq'] != seq+1 or row['previous'] != previous or _digest(row) != digest:
                    raise ValueError('Interaction journal sequence/hash differs')
                kind = row['kind']
                if seq == 0:
                    if kind != 'ledger' or row['schema_version'] != 1:
                        raise ValueError('Missing interaction journal header')
                    header = row
                    if watermark is not None and watermark.get('ledger_id') != header['ledger_id']:
                        raise ValueError('Interaction high-water identity differs')
                elif kind == 'segment_start':
                    sid = row['segment_id']
                    if sid in segments:
                        raise ValueError('Duplicate segment identity')
                    segments[sid] = dict(ended=False, run_dir=row['run_dir'],
                        parent_segment_id=row.get('parent_segment_id'),
                        resume_checkpoint=row.get('resume_checkpoint'), logical_baseline=row.get('logical_baseline'))
                else:
                    sid = row['segment_id']
                    if sid not in segments or segments[sid]['ended']:
                        raise ValueError('Event outside an active segment')
                    if kind == 'segment_end':
                        segments[sid]['ended'] = True
                        segments[sid]['outcome'] = row['outcome']
                    elif kind == 'group_start':
                        gid = row['group_uid']
                        if gid in groups or type(row['group_size']) is not int or row['group_size'] < 2:
                            raise ValueError('Invalid/duplicate group identity')
                        groups[gid] = dict(segment=sid, size=row['group_size'], episodes=[], collected=False, accepted=False, aborted=False)
                    elif kind == 'episode_start':
                        gid, eid = row['group_uid'], row['episode_uid']
                        group = groups[gid]
                        if group['segment'] != sid or group['aborted'] or group['collected'] or eid in episodes or row['index'] != len(group['episodes']):
                            raise ValueError('Invalid/duplicate episode identity')
                        if len(group['episodes']) >= group['size']:
                            raise ValueError('Too many episodes in a group')
                        episodes[eid] = dict(group=gid, segment=sid, requested=0, returned=0,
                            completed=False, aborted=False, logical_id=row['logical_episode_id'])
                        group['episodes'].append(eid)
                    elif kind in ('step_request', 'step_return', 'episode_end', 'episode_abort'):
                        episode = episodes[row['episode_uid']]
                        if episode['segment'] != sid or episode['completed'] or episode['aborted']:
                            raise ValueError('Event outside an active episode')
                        if kind == 'step_request':
                            if episode['requested'] != episode['returned'] or row['step'] != episode['requested']+1:
                                raise ValueError('Invalid control-step request')
                            episode['requested'] += 1
                        elif kind == 'step_return':
                            if episode['requested'] != episode['returned']+1 or row['step'] != episode['requested']:
                                raise ValueError('Invalid control-step return')
                            episode['returned'] += 1
                        elif kind == 'episode_end':
                            if row['steps'] != episode['returned'] or episode['requested'] != episode['returned']:
                                raise ValueError('Episode/control-step counts differ')
                            episode['completed'] = True
                        else:
                            episode['aborted'] = True
                    elif kind in ('group_collected', 'group_accepted', 'group_abort'):
                        group = groups[row['group_uid']]
                        if group['segment'] != sid or group['accepted'] or group['aborted']:
                            raise ValueError('Event outside an active group')
                        if kind == 'group_collected':
                            if group['collected'] or len(group['episodes']) != group['size'] or not all(episodes[e]['completed'] for e in group['episodes']):
                                raise ValueError('Incomplete group cannot be marked collected')
                            group['collected'] = True
                        elif kind == 'group_accepted':
                            if not group['collected']:
                                raise ValueError('Uncollected group cannot be accepted')
                            group['accepted'] = True
                        else:
                            group['aborted'] = True
                    else:
                        raise ValueError('Unknown interaction event: '+kind)
                seq, previous = row['seq'], digest
                if anchor is not None and seq == anchor['seq']:
                    if digest != anchor['sha256']:
                        raise ValueError('Checkpoint interaction anchor differs')
                    anchored = True
                if watermark is not None and seq == watermark['seq']:
                    if digest != watermark['sha256']:
                        raise ValueError('Interaction high-water hash differs')
                    watermark_matched = True
            except (ValueError, KeyError, TypeError) as exc:
                if not tolerant:
                    raise ValueError('Invalid interaction journal: '+str(exc)) from exc
                error = str(exc)
                break
    if header is None or not anchored:
        raise ValueError('Interaction journal missing header/checkpoint prefix')
    if not watermark_matched:
        if not tolerant:
            raise ValueError('Interaction journal missing high-water prefix')
        error = error or 'Interaction journal missing high-water prefix'
    requested = sum(e['requested'] for e in episodes.values())
    returned = sum(e['returned'] for e in episodes.values())
    unfinished = sum(not s['ended'] for s in segments.values())
    open_episodes = sum(not e['completed'] and not e['aborted'] for e in episodes.values())
    open_groups = sum(not g['accepted'] and not g['aborted'] for g in groups.values())
    prior_unknown = header['prior_history_unknown']
    summary = dict(schema_version=1, enabled=True, ledger_id=header['ledger_id'], journal=str(Path(path).resolve()),
        groups_started=len(groups), groups_collected=sum(g['collected'] for g in groups.values()),
        groups_accepted=sum(g['accepted'] for g in groups.values()),
        groups_aborted=sum(g['aborted'] for g in groups.values()), unfinished_groups=open_groups,
        episodes_started=len(episodes), episodes_completed=sum(e['completed'] for e in episodes.values()),
        episodes_aborted=sum(e['aborted'] for e in episodes.values()),
        distinct_logical_episode_ids=len({e['logical_id'] for e in episodes.values()}),
        control_step_requests=requested, control_steps_confirmed=returned,
        unconfirmed_step_requests=requested-returned, unfinished_segments=unfinished,
        unfinished_episodes=open_episodes, prior_history_unknown=prior_unknown,
        coverage_complete=not (prior_unknown or unfinished or open_episodes or open_groups or error or requested != returned),
        integrity_error=error, last_seq=seq, last_sha256=previous,
        high_water_verified=watermark_matched,
        coverage_scope='Instrumented policy calls in the supplied journal/head pair; joint loss or rollback needs external provenance',
        units='Policy env.step requests/returns only; reset/settle and physics substeps excluded',
        segments=segments, logical_baseline=header.get('logical_baseline'))
    return header, summary


def summarize_interactions(path):
    """Report a valid-prefix lower bound on damaged logs, never replace old bytes."""
    return _scan(path, tolerant=True)[1]


class InteractionLedger:
    def __init__(self, root, *, contract, run_dir, resume=None, prior_history_unknown=False,
                 logical_baseline=None, resume_checkpoint=None, budget_guard=None):
        import fcntl
        self.contract_sha256 = _digest(contract)
        self.budget_guard = budget_guard
        if resume is not None:
            if (not isinstance(resume, dict) or resume.get('schema_version') != 1
                    or not re.fullmatch('[0-9a-f]{32}', resume.get('ledger_id', ''))):
                raise ValueError('Invalid saved interaction identity')
            anchor = resume.get('anchor')
            if (not isinstance(anchor, dict) or type(anchor.get('seq')) is not int or anchor['seq'] < 2
                    or not re.fullmatch('[0-9a-f]{64}', anchor.get('sha256', ''))):
                raise ValueError('Invalid saved interaction checkpoint anchor')
            stored_root = Path(resume['root']).expanduser().resolve()
            if root is not None and Path(root).expanduser().resolve() != stored_root:
                raise ValueError('Tracked interaction root cannot silently change across resume')
            self.root, self.ledger_id = stored_root, resume['ledger_id']
            self.path = self.root/(self.ledger_id+'.jsonl')
            self.stream = self.path.open('r+', encoding='utf-8')
        else:
            if root is None:
                raise ValueError('New interaction tracking requires a root')
            self.root = Path(root).expanduser().resolve()
            self.root.mkdir(parents=True, exist_ok=True)
            self.ledger_id = uuid.uuid4().hex
            self.path = self.root/(self.ledger_id+'.jsonl')
            self.stream = self.path.open('x+', encoding='utf-8')
        self.seq, self.previous, self.finished, self.group_number = 0, '0'*64, False, 0
        self.write_failed = False
        self.segment_id = uuid.uuid4().hex
        try:
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            if resume is not None:
                header, summary = _scan(self.path, anchor=resume['anchor'])
                if header['ledger_id'] != self.ledger_id or header['contract_sha256'] != self.contract_sha256:
                    raise ValueError('Interaction ledger identity/training contract differs')
                self.seq, self.previous = summary['last_seq'], summary['last_sha256']
                self.stream.seek(0, os.SEEK_END)
            else:
                self._write('ledger', schema_version=1, ledger_id=self.ledger_id,
                    contract_sha256=self.contract_sha256, prior_history_unknown=bool(prior_history_unknown),
                    logical_baseline=logical_baseline)
            self._write('segment_start', run_dir=str(Path(run_dir).resolve()),
                resume_checkpoint=str(resume_checkpoint) if resume_checkpoint else None,
                parent_segment_id=resume.get('segment_id') if resume is not None else None,
                logical_baseline=logical_baseline)
            self._advance_head()
            _, observed = _scan(self.path)
            self.counts = dict(groups=observed['groups_started'], episodes=observed['episodes_started'],
                               steps=observed['control_step_requests'])
            if self.budget_guard is not None:
                self.budget_guard.bind_interactions(self.checkpoint_metadata(), observed)
        except BaseException:
            self.stream.close()
            raise

    def _write(self, kind, **fields):
        if self.write_failed:
            raise OSError('Interaction journal write failed; refusing further appends')
        row = dict(seq=self.seq+1, previous=self.previous, kind=kind, **fields)
        if kind != 'ledger':
            row['segment_id'] = self.segment_id
        digest = _digest(row)
        try:
            self.stream.write(json.dumps(dict(row, sha256=digest), sort_keys=True, separators=(',', ':'))+'\n')
            self.stream.flush()
            os.fsync(self.stream.fileno())
        except BaseException:
            self.write_failed = True
            raise
        self.seq, self.previous = row['seq'], digest
        if hasattr(self, 'counts'):
            key = {'group_start': 'groups', 'episode_start': 'episodes', 'step_request': 'steps'}.get(kind)
            if key:
                self.counts[key] += 1

    def guard(self, kind):
        if self.budget_guard is not None:
            self.budget_guard.check(kind, self.counts)

    def group(self, *, logical_attempt, logical_episode_start, group_size, **metadata):
        self.group_number += 1
        return GroupInteraction(self, self.group_number, logical_attempt, logical_episode_start, group_size, metadata)

    def _advance_head(self):
        target = Path(str(self.path)+'.head.json')
        _durable_json(target, dict(ledger_id=self.ledger_id, seq=self.seq, sha256=self.previous))

    def write_session(self, path):
        """Publish the restart pointer durably before any sampling starts."""
        metadata = self.checkpoint_metadata()
        if self.budget_guard is not None:
            metadata['resource_budget'] = self.budget_guard.reference()
        _durable_json(path, metadata)

    def checkpoint_metadata(self):
        return dict(schema_version=1, root=str(self.root), ledger_id=self.ledger_id,
            segment_id=self.segment_id, anchor=dict(seq=self.seq, sha256=self.previous))

    def finish(self, outcome):
        if not self.finished:
            self._write('segment_end', outcome=outcome)
            self.finished = True
        # Retry a failed head update without appending another end event.
        self._advance_head()
        return summarize_interactions(self.path)

    def close(self):
        self.stream.close()


class GroupInteraction:
    def __init__(self, ledger, number, attempt, episode_start, size, metadata):
        self.ledger, self.size, self.episode_start = ledger, size, episode_start
        self.uid = f'{ledger.ledger_id}:{ledger.segment_id}:g{number:06d}'
        self.fields = dict(group_uid=self.uid, group_size=size, logical_attempt=attempt, **metadata)
        self.started_flag, self.done, self.active = False, False, None
        self.next_index, self.completed_episodes, self.collected_flag = 0, 0, False

    def started(self):
        if self.started_flag:
            raise ValueError('Group already started')
        self.ledger.guard('group')
        self.ledger._write('group_start', **self.fields)
        self.started_flag = True

    def episode(self, index):
        if not self.started_flag or self.done or self.collected_flag or index != self.next_index or index >= self.size or (self.active and not self.active.done):
            raise ValueError('Invalid episode order/identity')
        self.active = EpisodeInteraction(self, index)
        self.next_index += 1
        return self.active

    def collected(self):
        if self.done or self.collected_flag or self.completed_episodes != self.size:
            raise ValueError('Cannot mark an incomplete group collected')
        self.ledger._write('group_collected', group_uid=self.uid)
        self.collected_flag = True

    def accepted(self):
        if self.done or not self.collected_flag:
            raise ValueError('Cannot accept an unobserved/incomplete group')
        self.ledger._write('group_accepted', group_uid=self.uid)
        self.done = True

    def aborted(self, error):
        if self.done or not self.started_flag:
            return
        if self.active is not None and not self.active.done:
            self.active.aborted(error)
        self.ledger._write('group_abort', group_uid=self.uid, error_type=type(error).__name__)
        self.done = True


class EpisodeInteraction:
    def __init__(self, group, index):
        self.group, self.requested, self.returned, self.done = group, 0, 0, False
        self.uid = f'{group.uid}:e{index:02d}'
        group.ledger.guard('episode')
        group.ledger._write('episode_start', group_uid=group.uid, episode_uid=self.uid,
            index=index, logical_episode_id=group.episode_start+index)

    def before_step(self):
        if self.done or self.requested != self.returned:
            raise ValueError('Previous step is still unconfirmed')
        self.group.ledger.guard('step')
        self.group.ledger._write('step_request', episode_uid=self.uid, step=self.requested+1)
        self.requested += 1

    def after_step(self):
        if self.done or self.requested != self.returned+1:
            raise ValueError('Control-step return without request')
        self.group.ledger._write('step_return', episode_uid=self.uid, step=self.requested)
        self.returned += 1

    def completed(self, steps):
        if self.done or steps != self.returned or self.requested != self.returned:
            raise ValueError('Observed policy steps differ from EpisodeResult.steps')
        self.group.ledger._write('episode_end', episode_uid=self.uid, steps=steps)
        self.done = True
        self.group.completed_episodes += 1

    def aborted(self, error):
        self.group.ledger._write('episode_abort', episode_uid=self.uid, error_type=type(error).__name__)
        self.done = True
