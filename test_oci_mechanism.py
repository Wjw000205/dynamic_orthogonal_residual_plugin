"""Controls for attributing changes to the channel mixing intervention."""
import unittest
import torch

from diagnose_oci_mechanism import AuditEncoder
from oci_net import Config, Encoder


class ChannelInterventionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4571)
        self.cfg = Config(4,(0,))
        self.x = torch.randn(11,23,4,dtype=torch.float64)
        self.b = torch.randn(11,17,1,dtype=torch.float64)

    def test_plain_instrumentation_preserves_values_and_gradients(self):
        ref = Encoder(self.cfg).double()
        copy = AuditEncoder(self.cfg,False).double()
        copy.load_state_dict(ref.state_dict())
        for net in (ref,copy):
            value = net(self.x,self.b)
            value.square().sum().backward()
        torch.testing.assert_close(ref(self.x,self.b),value,atol=1e-12,rtol=1e-12)
        for (k,a),(l,b) in zip(ref.named_parameters(),copy.named_parameters()):
            self.assertEqual(k,l)
            torch.testing.assert_close(a.grad,b.grad,atol=1e-11,rtol=1e-11)

    def test_swap_reaches_memory_only_through_weight_difference(self):
        swap = self.x[:,:,[0,2,1,3]]
        plain = AuditEncoder(self.cfg,False).double()
        with torch.no_grad():
            plain.channel[0].copy_(torch.tensor([.3,.5,-.4,.1]))
        role = AuditEncoder(self.cfg,True).double()
        role.load_state_dict(plain.state_dict())
        w = plain.channel[0].softmax(-1)
        for net in (plain,role):
            tokens,memory,_ = net.inspect(self.x,self.b)
            _,swapped,_ = net.inspect(swap,self.b)
            factor = w[1]*net.code[1]-w[2]*net.code[2] if net.role else w[1]-w[2]
            expected = (tokens[:,2]-tokens[:,1])*factor
            torch.testing.assert_close((swapped-memory)[:,0],expected,atol=1e-12,rtol=1e-12)
        plain.channel.data.zero_()
        role.channel.data.zero_()
        torch.testing.assert_close(plain(self.x,self.b),plain(swap,self.b),atol=1e-12,rtol=1e-12)
        self.assertGreater((role(self.x,self.b)-role(swap,self.b)).abs().max().item(),1e-5)


if __name__=="__main__":
    unittest.main()

