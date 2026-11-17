"""Check trajectory selection and source/native view coverage."""
import math
import unittest

from map_generation.observation_views import trajectory_anchors, window_view_coverage
from map_generation.information_graph import review


class ObservationViewTests(unittest.TestCase):
    def test_trajectory_keeps_both_ends_and_turn_or_stationary_views(self):
        rows = [dict(timestamp_ns=i*1_000_000_000, position_city_xyz_m=[x, 0, 0], heading_rad=h)
                for i, (x, h) in enumerate([(0, 0), (10, 0), (20, 0), (20, 0),
                                           (20, 0), (20, 0), (20, 0), (21, math.pi/2), (22, math.pi/2)])]
        self.assertEqual(trajectory_anchors(rows), [0, 2, 6, 7, 8])

    def test_one_pose_does_not_close_a_whole_trajectory_finding(self):
        decision = dict(source_id='median', task='source', choice='retain', evidence_ids=[],
                        required_properties=['native_visibility', 'complete_window_coverage'],
                        review_views=['early', 'middle', 'late'])
        graph = {'nodes': [{'id': 'median', 'kind': 'paint'}], 'edges': [], 'decisions': [decision]}
        item = {'source_id': 'median', 'verified_properties': {'native_visibility': True, 'complete_window_coverage': True},
                'view_checks': [dict(view_id='late', passed=True, source_image='real.jpg', native_image='native.png')]}
        result = review(graph, {'objects': [item]}, 'review.json')
        self.assertEqual(result['pending'], 1)
        self.assertEqual(result['feedback'][0]['observation_coverage']['unreviewed_views'], ['early', 'middle'])
        item['view_checks'] += [dict(view_id=k, passed=True, source_image=k+'.jpg', native_image=k+'.png') for k in ('early', 'middle')]
        self.assertEqual(review(graph, {'objects': [item]}, 'review2.json')['pending'], 0)

    def test_missing_native_pair_keeps_coverage_pending(self):
        result = window_view_coverage({'review_views': ['a']},
            {'view_checks': [{'view_id': 'a', 'passed': True, 'source_image': 'source.jpg'}]})
        self.assertFalse(result['complete'])


if __name__ == '__main__':
    unittest.main()
