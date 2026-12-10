import unittest
from predictor import execute,validate_source

class PredictorTests(unittest.TestCase):
    def test_independent_readouts(self):
        code='''def readout(s): return {"key":s["p"]}
def predict(s,robot,actions,query_steps):
    out=[]
    for i,a in enumerate(actions):
        s['p'][0]+=a['dx']
        if i+1 in query_steps:out.append(copy.deepcopy(s))
    return out
'''
        p={'code':code,'state':{'p':[0,0,0]},'robot_state':{},'actions':[{'dx':1},{'dx':2}],
           'query_steps':[1,2],'objects':['key']}
        result=execute(p)
        self.assertEqual(result['initial_readout']['key'],[0,0,0])
        self.assertEqual([x['key'][0] for x in result['readouts']],[1,3])

    def test_single_underscore_helper_allowed(self):
        validate_source('def _helper(x): return x\ndef readout(s): return _helper(s)')

    def test_private_access_still_forbidden(self):
        for code in ['x=math.__dict__','import os','x=copy._copy_dispatch','x=__builtins__']:
            with self.subTest(code=code),self.assertRaises(ValueError):validate_source(code)

if __name__=='__main__':unittest.main()
