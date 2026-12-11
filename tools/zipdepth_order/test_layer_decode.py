import unittest

import numpy as np

from layer_decode import (
    LEFT_FRONT, RIGHT_FRONT, TOUCHING, decode, group_regions, order_objects, score_objects,
    score_spans, truth_objects,
)


def logits(count, pairs, default=-6.0):
    out = np.full((count, count), default)
    for (i, j), value in pairs.items():
        out[i, j] = out[j, i] = value
    return out


class GroupingTests(unittest.TestCase):
    def test_joins_what_agrees_and_leaves_the_rest(self):
        said = group_regions(logits(5, {(0, 1): 4.0, (2, 3): 3.0}), np.ones(5, dtype=bool))
        self.assertEqual(said[0], said[1])
        self.assertEqual(said[2], said[3])
        self.assertEqual(len(set(said.tolist())), 3)

    def test_one_weak_yes_does_not_outvote_a_strong_no(self):
        # 0-1 are one object; 2 looks a little like 1 but clearly not like 0.
        said = group_regions(logits(3, {(0, 1): 5.0, (1, 2): 1.0, (0, 2): -5.0}), np.ones(3, dtype=bool))
        self.assertEqual(said[0], said[1])
        self.assertNotEqual(said[2], said[0])

    def test_two_weak_yeses_do_join(self):
        said = group_regions(logits(3, {(0, 1): 5.0, (1, 2): 1.0, (0, 2): 0.5}), np.ones(3, dtype=bool))
        self.assertEqual(len(set(said.tolist())), 1)

    def test_bar_and_unusable_regions(self):
        table = logits(3, {(0, 1): 2.0, (1, 2): 9.0})
        self.assertEqual(len(set(group_regions(table, np.ones(3, dtype=bool), bar=3.0).tolist())), 2)
        said = group_regions(table, np.array([True, True, False]))
        self.assertEqual(said[0], said[1])
        self.assertNotEqual(said[2], said[1])     # the unusable region stays alone
        self.assertEqual(sorted(set(said.tolist())), [0, 1])


class OrderTests(unittest.TestCase):
    def net(self, count, votes):
        out = np.zeros((count, count))
        for (a, b), weight in votes.items():
            out[a, b] += weight
            out[b, a] -= weight
        return out

    def test_a_chain_comes_out_in_order(self):
        order = order_objects(self.net(4, {(2, 0): 1.0, (0, 3): 1.0, (3, 1): 1.0}))
        self.assertEqual(order, [2, 0, 3, 1])

    def test_a_cycle_gives_way_at_its_weakest_vote(self):
        order = order_objects(self.net(3, {(0, 1): 5.0, (1, 2): 5.0, (2, 0): 0.5}))
        self.assertEqual(order, [0, 1, 2])

    def test_two_cycles_sharing_objects(self):
        votes = {(0, 1): 4.0, (1, 2): 4.0, (2, 3): 4.0, (3, 0): 1.0, (2, 0): 1.0, (3, 1): 0.5}
        order = order_objects(self.net(4, votes))
        self.assertEqual(order, [0, 1, 2, 3])


class DecodeTests(unittest.TestCase):
    def test_a_wrong_short_span_is_overruled_by_the_order(self):
        # Three objects stacked 0 over 1 over 2. The short span between 0 and 2 says the
        # opposite; the two long ones leave no room for it.
        left, right = np.array([0, 1, 2]), np.array([1, 2, 0])
        chance = np.array([[0.9, 0.05, 0.05], [0.9, 0.05, 0.05], [0.8, 0.1, 0.1]])
        out = decode(logits(3, {}), chance, np.ones(3, dtype=bool), left, right,
                     np.array([10.0, 10.0, 1.0]))
        self.assertEqual(out["order"], [0, 1, 2])
        self.assertEqual(out["span"].tolist(), [LEFT_FRONT, LEFT_FRONT, RIGHT_FRONT])
        self.assertEqual(sorted(out["layered"]), [(0, 1), (0, 2), (1, 2)])

    def test_spans_of_one_pair_vote_together_and_touching_is_kept(self):
        # Regions 0 and 1 are one object, in front of region 2 along a long span and (wrongly)
        # behind it along a short one. Region 3 only touches region 2.
        left, right = np.array([0, 1, 2, -1]), np.array([2, 2, 3, 0])
        chance = np.array([[0.9, 0.05, 0.05], [0.2, 0.7, 0.1], [0.1, 0.1, 0.8], [0.4, 0.4, 0.2]])
        out = decode(logits(4, {(0, 1): 6.0}), chance, np.ones(4, dtype=bool), left, right,
                     np.array([10.0, 2.0, 5.0, 5.0]))
        self.assertEqual(out["object"][0], out["object"][1])
        self.assertEqual(out["span"].tolist(), [LEFT_FRONT, LEFT_FRONT, TOUCHING, TOUCHING])
        self.assertEqual(len(out["touching"]), 1)

    def test_a_given_partition_is_ordered_as_it_is(self):
        left, right = np.array([0]), np.array([1])
        out = decode(None, np.array([[0.1, 0.8, 0.1]]), None, left, right, np.array([1.0]),
                     objects=np.array([0, 1]))
        self.assertEqual(out["order"], [1, 0])
        self.assertEqual(out["span"].tolist(), [RIGHT_FRONT])


class ScoreTests(unittest.TestCase):
    def test_true_objects_from_pair_labels(self):
        same = np.full((5, 5), -1)
        same[0, 1], same[0, 2], same[1, 2] = 1, 0, 0     # regions 3 and 4 have no label
        self.assertEqual(truth_objects(same).tolist(), [0, 0, 1, -1, -1])

    def test_object_scores(self):
        truth = np.array([0, 0, 1, 2, -1])
        right = score_objects(np.array([5, 5, 6, 7, 5]), truth)     # the unlabelled one is ignored
        self.assertEqual((right["objects"], right["objects right"], right["split objects right"],
                          right["drawings with all objects right"]), (3, 3, 1, 1))
        missed = score_objects(np.array([0, 1, 2, 3, 4]), truth)
        self.assertEqual((missed["objects right"], missed["split objects right"],
                          missed["objects wrongly joined"]), (2, 0, 0))
        joined = score_objects(np.array([0, 0, 0, 3, 4]), truth)
        self.assertEqual((joined["objects right"], joined["objects wrongly joined"],
                          joined["drawings with all objects right"]), (1, 2, 0))

    def test_span_scores(self):
        out = score_spans(np.array([0, 1, 2, 2, 0]), np.array([0, 0, 1, 2, -1]))
        self.assertEqual((out["occlusions"], out["occlusions right"], out["occlusions not cut"],
                          out["touching"], out["touching cut"], out["drawings with all spans right"]),
                         (3, 1, 1, 1, 0, 0))


if __name__ == "__main__":
    unittest.main()
