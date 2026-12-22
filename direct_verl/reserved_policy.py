"""Run under the formal campaign watch lock. Never use test files as training state."""
import importlib.util
from pathlib import Path
from d3_mopd.pbs import check, event, read, write, stamp, lock
from . import dual_gate as gate

def _helper(name):
    source = Path(__file__).resolve().parents[1] / 'scripts' / (name + '.py')
    spec = importlib.util.spec_from_file_location('_direct_' + name, source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cooldown = _helper('ab_reserved_cooldown')
socket_exit = _helper('ab_socket_exit')


def admission(pc, client):
    if gate.certificate().exists():
        return gate.require()
    for reserved in (False, True):
        if not (gate.test_dir(reserved) / 'accepted.json').is_file():
            continue
        try:
            job = gate.job_info(reserved)
            row = client.observe(job)
            if row['job_state'] == 'F' and str(row.get('Exit_status')) == '0':
                digest = gate.qualify(client, reserved)
                event(pc.LOG, 'DUAL_APPROVED', source=job['id'], certificate=digest, revision=pc.REV)
                return digest
        except Exception as exc:
            event(pc.LOG, 'DUAL_REVIEW', reserved=reserved, error=repr(exc), revision=pc.REV)
    return None


def route(pc, old, a, proof):
    if a == 'b':
        return old
    check(a == 'a', 'Unsupported arm')
    rs = read(pc.BASE / a / 'reserved.json', {})
    j = rs.get('job') or {}
    if not j and rs.get('folder'):
        j = (read(Path(rs['folder']) / 'intent.json') or {}).get('job') or {}
    if j:
        if j.get('dual_training'):
            check(proof and j.get('qualification_sha') == proof and j['revision'] == pc.REV,
                  'A2 lost its diagnostic binding')
            return pc
        check(j.get('revision') == pc.PRIOR, 'Unknown A3 release')
        return old
    return pc if proof else old


def queued_upgrade(pc, old, proof, client):
    # Only a still-queued, ungranted A3 Reserved request can yield to A2.
    # A3 running, SPOT running, an ambiguous intent or any existing owner wins.
    base, root = pc.BASE / 'a', pc.ROOT / 'a'
    st, rs = read(base / 'state.json'), read(base / 'reserved.json', {})
    j, spot = rs.get('job'), st.get('job')
    if (not proof or not j or not spot or j.get('dual_training') or rs.get('status') != 'STANDBY'
            or st.get('status') != 'STANDBY' or rs.get('handoff') or j['revision'] != pc.PRIOR
            or j.get('queue') != 'reserved' or spot.get('queue') != 'spot'
            or j.get('arm') != 'a' or spot.get('arm') != 'a'):
        return
    path = old.hand.retirement_path(base, j)
    f, sf = old.pw.bound('a', j), old.pw.bound('a', spot)
    def idle():
        return (not path.exists() and not pc.stopped() and not old.stopped()
                and st == read(base / 'state.json') and rs == read(base / 'reserved.json')
                and not any((p / k).exists() for p in (sf, f) for k in
                            ('boot.json','grant.json','owner.json','revoked.json','worker_error.json',
                             'training_binding.json','result.json','request.json','outcome.json')))
    if not idle() or client.observe(spot)['job_state'] != 'Q' or client.observe(j)['job_state'] != 'Q':
        return
    with lock(base / 'retirement.lock'), lock(root / 'guardian/writer.lock'), lock(root / 'writer.lock'):
        def allow():
            if (not idle() or not old.hand._fenced(root, base) or not pc.pw.original().allowed('a')
                    or not pc.pw.authorized('a') or gate.require() != proof
                    or old.hand._slot(root, j, 'reserved') != f or old.hand._request(root, j, f)
                    or client.observe(spot)['job_state'] != 'Q' or client.observe(j)['job_state'] != 'Q'
                    or not idle()):
                return False
            write(path, dict(mode='standby', id=j['id'], folder=str(f), script_sha=j['script_sha'],
                             request_sha=None, successor='qualified_A2', qualification_sha=proof,
                             checkpoint=old.latest('a'), **stamp()))
            return True
        client.cancel_queued(j, authorize=allow)


def run(pc, old, a, client):
    proof = admission(pc, client) if a == 'a' else None
    selected = route(pc, old, a, proof)
    if proof and selected is old:
        queued_upgrade(pc, old, proof, client)
    socket_exit.reconcile(selected, a, client)
    return cooldown.arm_tick(selected, a, client)
