"""Regression for #168227: a release must see a case alias of a file a transcript or a capture still holds."""
from pathlib import Path

import pytest

from gateway import session_ingress_media as media
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.test_native_media_budget import _authority, _staged


def test_a_transcript_mention_protects_the_file_from_a_release_of_its_case_alias(tmp_path, monkeypatch):
    db, owner = _authority(tmp_path, monkeypatch)
    with db:
        lower = media.capture_native_media([_staged(tmp_path, 'photo.png', 2048)['path']])[0]
        upper = media.capture_native_media([_staged(tmp_path, 'PHOTO.png', 2048)['path']])[0]
        if upper['path'] == lower['path'] or not Path(upper['path']).samefile(lower['path']):
            pytest.skip('case-sensitive volume')
        seed_session(db, 'keeper', 'cli')
        seed_messages(db, 'keeper', {'role': 'user', 'content': f"[Image attached at: {lower['path']}]"})
        removed = media.release_unheld_media(owner.persistence, [upper])
        assert (removed, Path(lower['path']).exists()) == (0, True)


def test_a_capture_reusing_the_file_under_a_case_alias_is_protected_by_its_lease(tmp_path, monkeypatch):
    import persistence.sqlite.authority._admission_media as ledger
    db, owner = _authority(tmp_path, monkeypatch)
    with db:
        upper = media.capture_native_media([_staged(tmp_path, 'PHOTO.png', 2048)['path']])[0]
        lower_path = Path(upper['path']).with_name('photo.png')
        if not lower_path.exists():
            pytest.skip('case-sensitive volume')
        real = ledger.history_mentions
        leases = []

        def then_another_capture_reuses_it(holder, references):
            snapshot = real(holder, references)
            lease = media.capture_lease()
            lease.__enter__()
            leases.append(lease)
            reused = media.capture_native_media([_staged(tmp_path, 'photo.png', 2048)['path']])[0]
            assert reused['path'] == str(lower_path)
            return snapshot
        monkeypatch.setattr(ledger, 'history_mentions', then_another_capture_reuses_it)
        try:
            removed = media.release_unheld_media(owner.persistence, [upper])
            assert leases, 'the transcript pass was not reached'
            assert (removed, lower_path.exists()) == (0, True)
        finally:
            for lease in leases:
                lease.__exit__(None, None, None)
