from pathlib import Path
import pytest
from iints_desktop.results import load_results_preview


@pytest.mark.parametrize('starts,ends,expected', [
    (list(range(0, 180, 5)), list(range(5, 181, 5)), '180.0 min'),
    (list(range(0, 123, 5)), list(range(5, 121, 5))+[123], '123.0 min'),
    ([100], [103], '3.0 min'),
    ([0, 5, 10], None, '10.0 min'),
])
def test_duration_uses_declared_interval_ends_without_inventing_a_sample_interval(tmp_path, starts, ends, expected):
    csv = tmp_path/'results.csv'
    header = 'time_minutes,glucose_actual_mgdl' + (',interval_end_minutes' if ends is not None else '')
    rows = [f'{start},120' + (f',{ends[i]}' if ends is not None else '') for i,start in enumerate(starts)]
    csv.write_text(header+'\n'+'\n'.join(rows)+'\n', encoding='utf-8')
    assert load_results_preview(csv).metrics['Duration'] == expected


@pytest.mark.parametrize('end', ['-1', '0', 'nan', 'inf', 'not-a-time'])
def test_invalid_interval_bounds_are_not_presented_as_valid_duration(tmp_path, end):
    csv = tmp_path/'results.csv'
    csv.write_text(f'time_minutes,interval_end_minutes,glucose_actual_mgdl\n0,{end},120\n', encoding='utf-8')
    assert load_results_preview(csv).metrics['Duration'] == 'Unavailable (invalid interval bounds)'
