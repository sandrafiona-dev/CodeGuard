import numpy as np
import pytest

from app.ml.commit_embeddings import embed_commits, load_embeddings, save_embeddings


@pytest.fixture(scope="module")
def model():
    # Imported here, not at the top: other tests check that torch is not loaded early.
    torch = pytest.importorskip("torch")
    from transformers import RobertaConfig, RobertaModel

    torch.manual_seed(0)
    config = RobertaConfig(
        vocab_size=200, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
        intermediate_size=64, max_position_embeddings=520, pad_token_id=1,
    )
    return RobertaModel(config, add_pooling_layer=False).eval()


SHORT = [0, 10, 11, 2]
LONG = [0, *range(20, 90), 2]


def row(commit_id, files):
    return {"commit_id": commit_id, "project": "p", "status": "ok" if files else "no_java_diff", "files": files}


def test_result_does_not_depend_on_which_chunks_share_a_batch(model):
    rows = [row("a", [[SHORT]]), row("b", [[LONG]])]
    alone = embed_commits(model, rows, batch_size=1)
    together = embed_commits(model, rows, batch_size=2)
    for name in ("first_token", "mean_token"):
        np.testing.assert_allclose(alone[name], together[name], atol=1e-5)


def test_vectors_stay_with_their_own_commit(model):
    rows = [row("long", [[LONG]]), row("short", [[SHORT]])]
    both = embed_commits(model, rows, batch_size=2)
    single = embed_commits(model, rows[1:], batch_size=2)
    assert list(both["commit_id"]) == ["long", "short"]
    np.testing.assert_allclose(both["first_token"][1], single["first_token"][0], atol=1e-5)


def test_file_with_many_chunks_does_not_outweigh_a_small_file(model):
    repeated = embed_commits(model, [row("a", [[LONG, LONG, LONG], [SHORT]])], batch_size=4)
    balanced = embed_commits(model, [row("a", [[LONG], [SHORT]])], batch_size=4)
    np.testing.assert_allclose(repeated["first_token"], balanced["first_token"], atol=1e-5)


def test_commits_without_java_text_are_left_out(model):
    result = embed_commits(model, [row("a", []), row("b", [[SHORT]])], batch_size=2)
    assert list(result["commit_id"]) == ["b"]


def test_saved_embeddings_can_be_loaded(model, tmp_path):
    result = embed_commits(model, [row("a", [[SHORT]])], batch_size=1)
    save_embeddings(tmp_path / "e.npz", result)
    loaded = load_embeddings(tmp_path / "e.npz")
    assert list(loaded["commit_id"]) == ["a"]
    np.testing.assert_allclose(loaded["first_token"], result["first_token"], atol=1e-3)
