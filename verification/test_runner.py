"""Regression checks for the isolated comparison and file validators."""
import pytest
import run_all as runner


def test_comparison_checks_types_keys_counts_and_tolerances():
    compare = runner.compare_json_recursive
    assert compare(True, 1)
    assert compare(1, 1.0)
    assert compare({'a': 1}, {'b': 1})
    assert compare(100000, 100001)
    assert compare(float('nan'), float('nan'))
    assert compare(float('inf'), float('inf'))
    assert compare([0.5], [0.5001])
    assert not compare([0.5], [0.50001])
    assert not compare([None, False], [None, False])


@pytest.mark.parametrize('text', ['NaN', '-Infinity', 'Infinity', '1e500'])
def test_nonfinite_is_not_reference_data(tmp_path, text):
    p = tmp_path / 'result.json'
    p.write_text(text)
    with pytest.raises(ValueError):
        runner.load_json(p)


def test_check_products_are_scoped_to_selected_stages():
    results, figures = runner.selected_outputs(None)
    assert len(results) == 8 and len(figures) == 28
    assert len({f.split('/')[-1] for f in results + figures}) == 36
    results, figures = runner.selected_outputs(['channel_c_run'])
    assert results == ['channel_c/results_C.json']
    assert len(figures) == 4 and all(f.startswith('channel_c/') for f in figures)
    results, figures = runner.selected_outputs(['calibration_run'])
    assert results == ['calibration/results_cal.json']
    assert len(figures) == 3 and all(f.startswith('calibration/') for f in figures)
    for step, prefix, expected_res in (
        ('channel_d_run', 'channel_d/', 'channel_d/results_D.json'),
        ('channel_e_run', 'channel_e/', 'channel_e/results_E.json'),
        ('channel_f_run', 'channel_f/', 'channel_f/results_F.json'),
    ):
        r, f = runner.selected_outputs([step])
        assert r == [expected_res]
        assert len(f) == 4 and all(img.startswith(prefix) for img in f)
    assert runner.selected_outputs(['verify_foundations']) == ([], [])
    assert runner.selected_outputs(['channel_d_symbolic', 'channel_e_symbolic', 'channel_f_symbolic']) == ([], [])


def test_stale_outputs_cannot_mask_noop_stage(tmp_path, monkeypatch, capsys):
    results, figures = runner.selected_outputs(['channel_c_run'])
    for rel in runner.INPUT_JSONS + results + figures:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('{}')

    def noop(root, py, only):
        assert root != tmp_path
        assert all(not (root / rel).exists() for rel in results + figures)
        return 0, [('channel_c_run', 0, 0.0)]

    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    monkeypatch.setattr(runner, 'run_pipeline', noop)
    monkeypatch.setattr('sys.argv', ['run_all.py', '--check', '--only', 'channel_c_run'])
    assert runner.main() == 1
    errors = capsys.readouterr().err
    assert all(rel in errors for rel in results + figures)
    assert all((tmp_path / rel).read_text() == '{}' for rel in results + figures)


def test_broken_or_blank_png_is_not_a_figure(tmp_path, monkeypatch):
    from PIL import Image
    monkeypatch.setattr(runner, 'INPUT_JSONS', [])
    monkeypatch.setattr(runner, 'selected_outputs', lambda only: ([], ['a.png']))
    p = tmp_path / 'a.png'
    p.write_bytes(b'not a png' * 256)
    assert runner.verify_artifacts(tmp_path)[0].startswith('Invalid figure')
    image = Image.new('RGB', (600, 600), 'white')
    image.save(p)
    assert runner.verify_artifacts(tmp_path) == ['Blank figure: a.png']
    image.putpixel((350, 350), (0, 0, 0))
    image.save(p)
    assert not runner.verify_artifacts(tmp_path)
