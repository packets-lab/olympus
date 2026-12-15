import unittest

import matplotlib.pyplot as plt
import numpy as np

from olympus.plots import plot_returns_watcher


class ReturnsPlottingTest(unittest.TestCase):
    def test_flow_page_groups_returns_by_flow_count(self):
        episodes = np.arange(7)
        returns = np.array([10.0, 12.0, 20.0, 22.0, 24.0, 99.0, 26.0])
        flows = np.array([1.0, 1.0, 4.0, 4.0, 4.0, np.nan, 4.0])

        fig = plot_returns_watcher._page_returns_flows(
            episodes, returns, flows, len(episodes), 'test',
        )
        self.addCleanup(plt.close, fig)

        self.assertIsNotNone(fig)
        self.assertEqual(len(fig.axes), 2)
        self.assertEqual(
            [tick.get_text() for tick in fig.axes[1].get_xticklabels()],
            ['1 flow', '4 flows'],
        )
        legend_labels = fig.axes[0].get_legend_handles_labels()[1]
        self.assertTrue(any(label.startswith('1 flow n=2')
                            for label in legend_labels))
        self.assertTrue(any(label.startswith('4 flows n=4')
                            for label in legend_labels))

    def test_flow_page_skips_csvs_without_flow_counts(self):
        fig = plot_returns_watcher._page_returns_flows(
            np.arange(2), np.array([1.0, 2.0]),
            np.array([np.nan, np.nan]), 2, 'test',
        )

        self.assertIsNone(fig)

    def test_reward_page_orders_wall_time_and_filters_to_current_episodes(self):
        data = {
            'episode': np.array([0., 1., 9.]),
            'elapsed_s': np.array([7200., 3600., 10800.]),
            'bandwidth_reward': np.array([20., 10., 90.]),
            'delay_penalty': np.array([-2., -1., -9.]),
            'fairness_penalty': np.array([-1., 0., -9.]),
            'kalman_bonus': np.array([6., 2., 9.]),
            'final_reward': np.array([23., 11., 81.]),
        }

        fig = plot_returns_watcher._page_reward_components(
            data, np.array([0, 1]), 2, 'test', by_time=True,
        )
        self.addCleanup(plt.close, fig)

        self.assertEqual(fig.axes[1].get_xlabel(), 'Elapsed training time (hours)')
        np.testing.assert_array_equal(fig.axes[0].lines[0].get_xdata(), [1, 2])
        np.testing.assert_array_equal(fig.axes[0].lines[0].get_ydata(), [10, 20])
        np.testing.assert_array_equal(fig.axes[0].lines[2].get_ydata(), [-1, -2])
        np.testing.assert_array_equal(fig.axes[1].lines[0].get_ydata(), [11, 23])

    def test_reward_page_skips_missing_summary(self):
        self.assertIsNone(plot_returns_watcher._page_reward_components(
            None, np.array([0]), 1, 'test',
        ))

    def test_nonzero_fairness_page_keeps_solo_and_zero_ticks_distinct(self):
        data = dict(episode=np.array([0., 1., 2., 9.]),
                    multiflow_joint_ticks=np.array([0., 2., 4., 1.]),
                    nonzero_r_fair_ticks=np.array([0., 1., 4., 1.]),
                    nonzero_r_fair_fraction=np.array([np.nan, .5, 1., 1.]),
                    multiflow_r_fair_mean=np.array([np.nan, .2, .1, .3]),
                    nonzero_r_fair_mean=np.array([np.nan, .4, .1, .3]),
                    nonzero_fairness_cost_mean=np.array([np.nan, 4., 1., 3.]))
        fig = plot_returns_watcher._page_nonzero_r_fair(data, np.array([0, 1, 2]), 3, 'test')
        self.addCleanup(plt.close, fig)
        self.assertEqual(len(fig.axes), 3)
        np.testing.assert_allclose(fig.axes[0].lines[1].get_ydata()[-1], .16)
        np.testing.assert_allclose(fig.axes[0].lines[3].get_ydata()[-1], 2/15)
        np.testing.assert_allclose(fig.axes[1].lines[1].get_ydata()[-1], 1.6)
        np.testing.assert_allclose(fig.axes[2].lines[1].get_ydata()[-1], 500/6)
        self.assertIn('Solo ticks are excluded', ' '.join(t.get_text() for t in fig.texts))

    def test_paper_page_shows_all_five_raw_and_weighted_terms_even_when_zero(self):
        data = dict(episode=np.array([0., 1., 9.]), elapsed_s=np.array([7200., 3600., 9000.]),
                    r_thr=np.array([1., 2., 99.]), r_lat=np.zeros(3),
                    r_loss=np.array([.01, .02, .99]), r_fair=np.zeros(3),
                    r_stab=np.array([.2, .4, 99.]), unclipped=np.array([.088, .176, 99.]),
                    final_reward=np.array([.088, .1, .1]),
                    clip_adjustment=np.array([0., -.076, -98.9]))
        figure = plot_returns_watcher._page_astraea_reward_components(
            data, np.array([0, 1]), 2, 'test', by_time=True)
        self.addCleanup(plt.close, figure)
        self.assertEqual(len(figure.axes), 12)
        for index, name in enumerate(('Throughput', 'Latency', 'Loss', 'Fairness', 'Stability')):
            self.assertIn(name, figure.axes[2*index].get_title(loc='left'))
            self.assertIn(name, figure.axes[2*index+1].get_title(loc='left'))
        # Even identically zero latency and fairness retain their plotted curves.
        np.testing.assert_array_equal(figure.axes[2].lines[0].get_ydata(), [0., 0.])
        np.testing.assert_allclose(figure.axes[1].lines[0].get_ydata(), [.2, .1])
        np.testing.assert_allclose(figure.axes[5].lines[0].get_ydata(), [-.02, -.01])
        np.testing.assert_array_equal(figure.axes[0].lines[0].get_xdata(), [1., 2.])
        self.assertEqual(figure.axes[-1].get_xlabel(), 'Elapsed training time (hours)')
        self.assertIn('Clipping', figure.axes[-1].get_title(loc='left'))


if __name__ == '__main__':
    unittest.main()
