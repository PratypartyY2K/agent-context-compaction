import json
import tempfile
import unittest
from pathlib import Path

import analyze_cse597_final as af

class FinalAnalysisTest(unittest.TestCase):
    def test_operands(self):
        shipment = {'family':'shipment','case_id':'shipment_v00'}
        truth = {'approved_units':37, 'total_credits':148}
        self.assertTrue(af.derived_inputs_visible('ApprovedUnits=37 CreditRate=4',shipment,truth)['both_operands_visible'])
        self.assertFalse(af.derived_inputs_visible('ApprovedUnits=37 CreditRate=6',shipment,truth)['both_operands_visible'])
        laboratory = {'family':'laboratory','case_id':'laboratory_v00'}
        truth2 = {'approved_score':15,'weighted_score':45}
        self.assertTrue(af.derived_inputs_visible('ApprovedScore=15 Coefficient=3',laboratory,truth2)['both_operands_visible'])

    def test_reasoning_is_not_success(self):
        self.assertEqual(af.completion_reason({'finish_reason':'length','completed':False,'correct':False,'raw_response':'ANSWER: GOOD'}),'length')
        self.assertEqual(af.completion_reason({'finish_reason':'stop','completed':True,'correct':True}),'completed_correct')

    def test_group_denominators_and_pairs(self):
        def mk(mode,k,case,retained,correct):
            return {'mode':mode,'k':k,'case_id':case,'family':'shipment','repeat':0,'direct_n':4,'direct_visible_n':retained,
                    'direct_provenance_n':retained,'both_operands_visible':bool(retained),
                    'probe_n':5,'probe_completed_n':4,'probe_correct_completed_n':3,
                    'task_scored':True,'task_completed':True,'task_correct':correct,
                    'final_tokens_estimated':1000 if k==0 else 100,'compaction_wall_ms':50,'task_latency_ms':1000}
        d=[mk('off',0,'shipment_v00',4,True),mk('sync',1,'shipment_v00',2,False)]
        probes=[{'mode':r['mode'],'k':r['k'],'completed':i!=4,'correct_completed':i!=4 and i!=3} for r in d for i in range(5)]
        summ=af.summarize(d,probes)
        self.assertEqual(summ[0]['direct_total'],4)
        self.assertEqual(summ[1]['direct_visible_rate'],.5)
        _,pairs=af.pairs(d)
        self.assertEqual(pairs[0]['mean_token_savings_fraction'],.9)
        self.assertEqual(pairs[0]['mean_task_success_delta'],-1)

    def test_end_to_end_folder_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'ground_truth').mkdir()
            (root/'ground_truth'/'shipment_v00.json').write_text(json.dumps({'tracking_token':'TRK-1','lead_auditor':'AUD-1','approved_units':37,'total_credits':148,'final_receipt':'RCPT-1'}))
            rows=[]
            for mode,k in [('off',0),('sync',1)]:
                cond=f'shipment_v00_r00__{mode}__k{k}'
                folder=root/'conditions'/cond
                folder.mkdir(parents=True)
                history=[{'role':'user','content':'TrackingToken=TRK-1 LeadAuditor=AUD-1 ApprovedUnits=37 CreditRate=4 FinalReceipt=RCPT-1'}]
                (folder/'final_active_context.json').write_text(json.dumps(history))
                row={'condition_id':cond,'case_id':'shipment_v00','family':'shipment','repeat':0,
                     'mode':mode,'requested_compactions':k,'actual_commits':k,'protocol_valid':True,
                     'final_exact_value_visible':{'tracking_token':True,'lead_auditor':True,'approved_units':True,'total_credits':False,'final_receipt':True},
                     'final_quote_provenance_proxy':{'tracking_token':True,'lead_auditor':True,'approved_units':True,'total_credits':False,'final_receipt':True},
                     'final_tokens_estimated':1000 if k==0 else 300,'compaction_wall_ms':5,
                     'checkpoints':[] if k==0 else [{'checkpoint':4,'exact_value_visible':{'tracking_token':True,'lead_auditor':True},'quote_provenance_proxy':{'tracking_token':True,'lead_auditor':True}}],
                     'final_probes':[{'field':'tracking_token','completed':True,'correct':True,'finish_reason':'stop','latency_ms':100}],
                     'final_task':{'completed':True,'task_correct':True,'latency_ms':200,'finish_reason':'stop'}}
                rows.append(row)
            (root/'primary_results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            af.main([str(root)])
            self.assertTrue((root/'final_analysis'/'corrected_metrics.csv').is_file())
            with self.assertRaises(SystemExit):
                af.main([str(root)])

if __name__=='__main__':
    unittest.main()
