"""Offline regression checks against the scaled stylesheet shipped to Gradio."""
import re
import unittest

from highlight_agent.frontend.nle_assets import NLE_CSS


class OptionStyles(unittest.TestCase):
    def rule(self, *parts):
        for selector, body in re.findall(r'([^{}]+)\{([^{}]*)\}', NLE_CSS):
            if all(part in selector for part in parts):
                return body
        self.fail(f'Missing shared rule: {parts}')

    def test_one_responsive_grid(self):
        grid = self.rule('.settings-choice .wrap ')
        self.assertIn('auto-fit', grid)
        self.assertIn('min(100%', grid)
        self.assertIn('gap: calc(6px * var(--nle-ui,1))', grid)
        self.assertNotRegex(NLE_CSS, r'#(?:assess_mode|advanced_mode|merge_encoder)[^{}]*\.wrap\s*\{[^}]*gap:')
        self.assertIn('--panel-gap: var(--settings-gap) !important', NLE_CSS)

    def test_click_target_and_dropdown_states(self):
        label = '.settings-panel .settings-choice .wrap label'
        option = '[role="option"]'
        row = self.rule(label, option)
        for prop in ('width: 100%', 'cursor: pointer', 'min-height: calc(36px',
                     'font-size: calc(14px', 'border-radius: calc(7px'):
            self.assertIn(prop, row)
        self.assertIn('border-color: #bc8737', self.rule(label + ':has(input:checked)', 'aria-selected'))
        self.assertIn('outline:', self.rule(label + ':has(input:focus-visible)', option + ':focus-visible'))
        self.assertIn('border-color:', self.rule(label + ':hover', '.highlighted'))
        self.assertIn('background: var(--panel-accent)', self.rule('[type="radio"]', '[type="checkbox"]):checked'))

    def test_action_sizes_and_primary_fill(self):
        secondary = ('#model_refresh', '#weight_cancel', '#weight_refresh', '#accel_refresh', '#ai_runtime_install')
        rules = [(s, b) for s, b in re.findall(r'([^{}]+)\{([^{}]*)\}', NLE_CSS)
                 if all(key in s for key in secondary)]
        primary = ' '.join(b for s, b in rules if '#weight_install' in s)
        self.assertIn('height: var(--field-height) !important', primary)
        self.assertIn('border-radius: var(--input-radius)', primary)
        self.assertIn('font-size: calc(14px', primary)
        self.assertNotIn('background:', primary)
        self.assertTrue(any('background:' in b and ':hover' not in s for s, b in rules))
        self.assertTrue(any(':not(:disabled):hover' in s for s, b in rules))

    def test_fields_and_pair_are_scoped(self):
        fields = self.rule('.settings-panel .modal-body', 'input[type="password"]', ':not(.settings-slider *)')
        self.assertIn('min-height: var(--field-height)', fields)
        self.assertIn('border-radius: var(--input-radius)', fields)
        pair = self.rule('.settings-panel .settings-pair', ':has(#min_clip_d)', ':has(#max_clip_d)')
        self.assertIn('align-items: flex-end', pair)
        self.assertIn('flex-wrap: wrap', self.rule('.settings-panel .settings-pair '))
