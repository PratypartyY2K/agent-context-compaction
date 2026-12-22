import json
import unittest
from unittest.mock import patch
import run_cse597_primary as main

class PrimaryHarnessTests(unittest.TestCase):
    def test_original_history_unchanged_at_variant_zero(self):
        import run_repeated_compaction_pilot as pilot
        for family in ['shipment', 'laboratory']:
            self.assertEqual(main.synthetic_case(family,0)['blocks'], pilot.messages_for_case(family)['blocks'])

    def test_variant_truth_present_in_source(self):
        for family in ('shipment', 'laboratory'):
            for variant in range(3):
                case = main.synthetic_case(family, variant)
                source = main.text_of(sum(case['blocks'], []))
                for key in case['early_fields']:
                    self.assertIn(str(case['truth'][key]), source)
                self.assertEqual(case['truth'][case['fields'][3]],
                                 case['truth'][case['fields'][2]] * (4 + variant%3 if family == 'shipment' else 3+variant%3))

    def test_probe_parser_conservative(self):
        self.assertEqual(main.extract_probe_value('<think>long notes</think>\nANSWER: TRK-7319','TRK-7319'),'TRK-7319')
        self.assertIsNone(main.extract_probe_value('Notes\nNo final answer','TRK-7319'))
        self.assertEqual(main.extract_probe_value('{"answer": 42}',42), 42)
        self.assertFalse(main.grade_probe(None,'TRK-7319'))

    def test_provenance_does_not_count_unverified_claims(self):
        c = main.synthetic_case('shipment',0)
        msgs = [{'role':'user','content':'[SLM COMPACTED CONTEXT]\nOther recorded tool observations:\n- Tool-result message 3: CreditRate=4\nUNVERIFIED CLAIMS:\n- TrackingToken=TRK-7319'}]
        self.assertTrue(main.source_value_presence(msgs,c)['tracking_token'])
        self.assertFalse(main.quote_provenance(msgs,c)['tracking_token'])

    def test_probe_truncation_separate_from_factual_score(self):
        case=main.synthetic_case('shipment',0)
        with patch.object(main,'model_request',return_value={'raw_response':'<think>TRK-7319','finish_reason':'length','latency_ms':1,'usage':{}}):
            result=main.independent_probe(type('A',(),{'probe_max_tokens':32})(),case,[],'tracking_token','FINAL')
        self.assertFalse(result['completed'])
        self.assertFalse(result['correct'])
        self.assertIsNone(result['parsed'])

if __name__ == '__main__':
    unittest.main()
