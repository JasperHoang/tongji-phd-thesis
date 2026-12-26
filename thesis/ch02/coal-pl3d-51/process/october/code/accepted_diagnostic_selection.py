"""Apply a reviewed diagnostic terminal only to its explicitly superseded branch."""
from accepted_diagnostic_terminal import verify_terminal


def select_terminal(root, case_id, current_hash, current_formal, is_live, cache=None):
    result = verify_terminal(root, case_id, cache)
    if result is None or is_live:
        return None
    adoption = result['adoption']
    identity = ({k: current_formal.get(k) for k in ('output', 'pid', 'created', 'command')}
                if current_formal else None)
    if identity != adoption['superseded_formal_identity']:
        return None
    allowed = set(adoption['superseded_checkpoint_sha256']) | {result['source_hash']}
    if current_hash not in allowed:
        return None
    return result
