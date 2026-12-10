import unittest
from contract_repair import shape_issue, format_contract

class ContractRepairTests(unittest.TestCase):
    def test_identifies_nested_array_length_without_changing_state(self):
        old={'controller':{'right':[0]*6}}
        new={'controller':{'right':[1]*7}}
        self.assertIn('controller.right',shape_issue(old,new))
        self.assertIn('6',shape_issue(old,new))
        self.assertIn('7',shape_issue(old,new))
        self.assertEqual(len(new['controller']['right']),7)

    def test_numeric_values_can_change_without_shape_change(self):
        self.assertEqual(shape_issue({'p':[0,1.0,2]},{'p':[5.0,3,4]}),'')

    def test_contract_requires_every_object_including_static_toolbox(self):
        text=format_contract(['hammer','toolbox'])
        self.assertIn('toolbox',text)
        self.assertIn('predict(state, robot_state, actions, query_steps)',text)
        self.assertIn('initial_state_json',text)
        self.assertIn('static',text)

if __name__=='__main__':unittest.main()
