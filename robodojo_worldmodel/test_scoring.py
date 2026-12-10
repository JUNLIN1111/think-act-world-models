import unittest
from scoring import score_prediction

class ScoringTests(unittest.TestCase):
    def test_separates_observation_and_dynamics(self):
        truth={'frames':[{'positions':{'a':[0,0,0]}},{'positions':{'a':[.1,0,0]}}]}
        p={'valid':True,'initial_readout':{'a':[.02,0,0]},'readouts':[{'a':[.12,0,0]}]}
        r=score_prediction(p,truth)
        self.assertAlmostEqual(r['position_cm'],2)
        self.assertAlmostEqual(r['initial_cm'],2)
        self.assertAlmostEqual(r['displacement_cm'],0)
        self.assertAlmostEqual(r['oracle_stationary_cm'],10)

    def test_invalid_is_not_zero_error(self):
        r=score_prediction({'valid':False,'error':'bad code'},{})
        self.assertEqual(r['status'],'invalid')
        self.assertNotIn('position_cm',r)

if __name__=='__main__':unittest.main()
