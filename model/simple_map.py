import torch
import torch.nn as nn
import os
from utils.hparams import HParam


class VoiceFilter(nn.Module):
    def __init__(self, hp):
        super(VoiceFilter, self).__init__()
        self.hp = hp
        self.n_frames = int(hp.audio.sample_rate*hp.data.audio_len//hp.audio.hop_length+1)
        assert hp.audio.n_fft // 2 + 1 == hp.audio.num_freq == hp.model.fc2_dim, \
            "stft-related dimension mismatch"
        self.dilation=[2,4,8,16]
        self.first_layer = nn.Sequential(
            nn.ZeroPad2d((2,2,2,2)),
            nn.Conv2d(1,128,kernel_size=5),
            nn.ReLU(),
            )
        block = []
        for dilation in self.dilation:
            block+=[Encoder(hp,128,128,dilation)]
        self.encoder = nn.Sequential(*block)
        self.last_layer = nn.Sequential(
            nn.ConvTranspose2d(128,1,kernel_size=5,padding=(2,2)),
            nn.Sigmoid()
            )
        




    def forward(self, x1):
        x1 = x1.unsqueeze(1)
        x1 = self.first_layer(x1)
        x1 = self.encoder(x1)
        x1 = self.last_layer(x1)
        return x1
    


class Encoder(nn.Module):
    def __init__(self, hp, in_channels, out_channels,dilation):
        super(Encoder, self).__init__()
        self.hp = hp
        self.n_frames = int(hp.audio.sample_rate*hp.data.audio_len//hp.audio.hop_length+1)
        self.conv = nn.Sequential(
            nn.ZeroPad2d((dilation*2,dilation*2,2,2)),
            nn.Conv2d(in_channels,in_channels,kernel_size=(5,5),dilation=(1,dilation),padding='valid'),
            nn.ReLU(),
            )
        self.skip = nn.Sequential(
            nn.Conv2d(in_channels,out_channels,kernel_size=1),
            nn.ReLU(),
        )
        
    def forward(self,ipt):
        x1 = self.conv(ipt)
        x1 = x1.transpose(-2,-1)
        x1 = self.conv(x1)
        x1 = x1.transpose(-2,-1)
        x2 = self.skip(ipt)
        x3 = x1*x2
        return x3

    


def check_parameters(net):
    '''
        Returns module parameters. Mb
    '''
    parameters = sum(param.numel() for param in net.parameters())
    return parameters / 10**6   


def test_simple_map(hp):
    mix_mag = torch.rand(1,501,601).cuda()
    nnet = VoiceFilter(hp).cuda()
    s = nnet(mix_mag)
    print(str(check_parameters(nnet))+' Mb')
    print(s.shape)

if __name__=="__main__":
    base_dir = os.getcwd()
    print(base_dir)
    config_path = os.path.join('\\'.join(os.getcwd().split('\\')[:-1]),'config/default.yaml')
    hp = HParam(config_path)
    test_simple_map(hp)