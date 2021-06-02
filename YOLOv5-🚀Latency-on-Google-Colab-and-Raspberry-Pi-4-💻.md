### What is Latency in YOLO?
Latency is a measure of delayness. In a YOLO network, latency measures the time that is taken by each layer in the YOLO network to transmit some data from one layer to the adjacent layer and to reach its destination across the network.  It is usually measured as a round trip delay - the time taken for information to get to its destination and back again.

### Performance Evaluation on Google Colab

#### With GPU Enabled

```
YOLOv5 :rocket: v5.0-44-g5afe783 torch 1.8.1+cu101 CPU
                 from  n    params  module                                  arguments                     
  0                -1  1      3520  models.common.Focus                     [3, 32, 3]                    
  1                -1  1     18560  models.common.Conv                      [32, 64, 3, 2]                
  2                -1  1     18816  models.common.C3                        [64, 64, 1]                   
  3                -1  1     73984  models.common.Conv                      [64, 128, 3, 2]               
  4                -1  1    156928  models.common.C3                        [128, 128, 3]                 
  5                -1  1    295424  models.common.Conv                      [128, 256, 3, 2]              
  6                -1  1    625152  models.common.C3                        [256, 256, 3]                 
  7                -1  1   1180672  models.common.Conv                      [256, 512, 3, 2]              
  8                -1  1    656896  models.common.SPP                       [512, 512, [5, 9, 13]]        
  9                -1  1   1182720  models.common.C3                        [512, 512, 1, False]          
 10                -1  1    131584  models.common.Conv                      [512, 256, 1, 1]              
 11                -1  1         0  torch.nn.modules.upsampling.Upsample    [None, 2, 'nearest']          
 12           [-1, 6]  1         0  models.common.Concat                    [1]                           
 13                -1  1    361984  models.common.C3                        [512, 256, 1, False]          
 14                -1  1     33024  models.common.Conv                      [256, 128, 1, 1]              
 15                -1  1         0  torch.nn.modules.upsampling.Upsample    [None, 2, 'nearest']          
 16           [-1, 4]  1         0  models.common.Concat                    [1]                           
 17                -1  1     90880  models.common.C3                        [256, 128, 1, False]          
 18                -1  1    147712  models.common.Conv                      [128, 128, 3, 2]              
 19          [-1, 14]  1         0  models.common.Concat                    [1]                           
 20                -1  1    296448  models.common.C3                        [256, 256, 1, False]          
 21                -1  1    590336  models.common.Conv                      [256, 256, 3, 2]              
 22          [-1, 10]  1         0  models.common.Concat                    [1]                           
 23                -1  1   1182720  models.common.C3                        [512, 512, 1, False]          
 24      [17, 20, 23]  1    229245  Detect                                  [80, [[10, 13, 16, 30, 33, 23], [30, 61, 62, 45, 59, 119], [116, 90, 156, 198, 373, 326]], [128, 256, 512]]
Model Summary: 283 layers, 7276605 parameters, 7276605 gradients, 17.1 GFLOPS

 time (ms)     GFLOPS     params  module
     11.90       0.18       3520  models.common.Focus
      8.65       0.24      18560  models.common.Conv
     15.68       0.24      18816  models.common.C3
      6.20       0.24      73984  models.common.Conv
     20.03       0.50     156928  models.common.C3
      5.97       0.24     295424  models.common.Conv
     17.69       0.50     625152  models.common.C3
      8.36       0.24    1180672  models.common.Conv
     15.80       0.13     656896  models.common.SPP
     10.73       0.24    1182720  models.common.C3
      1.35       0.03     131584  models.common.Conv
      0.70       0.00          0  torch.nn.modules.upsampling.Upsample
      0.16       0.00          0  models.common.Concat
     11.79       0.29     361984  models.common.C3
      1.22       0.03      33024  models.common.Conv
      1.33       0.00          0  torch.nn.modules.upsampling.Upsample
      0.29       0.00          0  models.common.Concat
     11.75       0.29      90880  models.common.C3
      3.47       0.12     147712  models.common.Conv
      0.10       0.00          0  models.common.Concat
      8.68       0.24     296448  models.common.C3
      3.87       0.12     590336  models.common.Conv
      0.04       0.00          0  models.common.Concat
     10.87       0.24    1182720  models.common.C3
      5.37       0.18     229245  Detect
182.0ms total
```

#### With GPU Disabled

```

YOLOv5 🚀 v5.0-100-g4a8d238 torch 1.8.1+cu101 CPU


                 from  n    params  module                                  arguments                     
  0                -1  1      3520  models.common.Focus                     [3, 32, 3]                    
  1                -1  1     18560  models.common.Conv                      [32, 64, 3, 2]                
  2                -1  1     18816  models.common.C3                        [64, 64, 1]                   
  3                -1  1     73984  models.common.Conv                      [64, 128, 3, 2]               
  4                -1  1    156928  models.common.C3                        [128, 128, 3]                 
  5                -1  1    295424  models.common.Conv                      [128, 256, 3, 2]              
  6                -1  1    625152  models.common.C3                        [256, 256, 3]                 
  7                -1  1   1180672  models.common.Conv                      [256, 512, 3, 2]              
  8                -1  1    656896  models.common.SPP                       [512, 512, [5, 9, 13]]        
  9                -1  1   1182720  models.common.C3                        [512, 512, 1, False]          
 10                -1  1    131584  models.common.Conv                      [512, 256, 1, 1]              
 11                -1  1         0  torch.nn.modules.upsampling.Upsample    [None, 2, 'nearest']          
 12           [-1, 6]  1         0  models.common.Concat                    [1]                           
 13                -1  1    361984  models.common.C3                        [512, 256, 1, False]          
 14                -1  1     33024  models.common.Conv                      [256, 128, 1, 1]              
 15                -1  1         0  torch.nn.modules.upsampling.Upsample    [None, 2, 'nearest']          
 16           [-1, 4]  1         0  models.common.Concat                    [1]                           
 17                -1  1     90880  models.common.C3                        [256, 128, 1, False]          
 18                -1  1    147712  models.common.Conv                      [128, 128, 3, 2]              
 19          [-1, 14]  1         0  models.common.Concat                    [1]                           
 20                -1  1    296448  models.common.C3                        [256, 256, 1, False]          
 21                -1  1    590336  models.common.Conv                      [256, 256, 3, 2]              
 22          [-1, 10]  1         0  models.common.Concat                    [1]                           
 23                -1  1   1182720  models.common.C3                        [512, 512, 1, False]          
 24      [17, 20, 23]  1    229245  Detect                                  [80, [[10, 13, 16, 30, 33, 23], [30, 61, 62, 45, 59, 119], [116, 90, 156, 198, 373, 326]], [128, 256, 512]]
Model Summary: 283 layers, 7276605 parameters, 7276605 gradients, 17.1 GFLOPS

 time (ms)     GFLOPS     params  module
     13.14       0.18       3520  models.common.Focus
      8.78       0.24      18560  models.common.Conv
     16.85       0.24      18816  models.common.C3
      7.07       0.24      73984  models.common.Conv
     22.18       0.50     156928  models.common.C3
      6.25       0.24     295424  models.common.Conv
     18.94       0.50     625152  models.common.C3
      8.16       0.24    1180672  models.common.Conv
     16.75       0.13     656896  models.common.SPP
     11.16       0.24    1182720  models.common.C3
      2.13       0.03     131584  models.common.Conv
      0.69       0.00          0  torch.nn.modules.upsampling.Upsample
      0.17       0.00          0  models.common.Concat
     10.76       0.29     361984  models.common.C3
      1.23       0.03      33024  models.common.Conv
      1.24       0.00          0  torch.nn.modules.upsampling.Upsample
      0.33       0.00          0  models.common.Concat
     12.38       0.29      90880  models.common.C3
      3.37       0.12     147712  models.common.Conv
      0.11       0.00          0  models.common.Concat
     10.32       0.24     296448  models.common.C3
      4.52       0.12     590336  models.common.Conv
      0.02       0.00          0  models.common.Concat
     11.17       0.24    1182720  models.common.C3
      5.72       0.18     229245  Detect
193.5ms total
```

### Performance Evaluation on Raspberry Pi 4


```
YOLOv5 🚀 v5.0-100-g4a8d238 torch 1.7.0a0+e85d494 CPU


                 from  n    params  module                                  arguments                     
  0                -1  1      3520  models.common.Focus                     [3, 32, 3]                    
  1                -1  1     18560  models.common.Conv                      [32, 64, 3, 2]                
  2                -1  1     18816  models.common.C3                        [64, 64, 1]                   
  3                -1  1     73984  models.common.Conv                      [64, 128, 3, 2]               
  4                -1  1    156928  models.common.C3                        [128, 128, 3]                 
  5                -1  1    295424  models.common.Conv                      [128, 256, 3, 2]              
  6                -1  1    625152  models.common.C3                        [256, 256, 3]                 
  7                -1  1   1180672  models.common.Conv                      [256, 512, 3, 2]              
  8                -1  1    656896  models.common.SPP                       [512, 512, [5, 9, 13]]        
  9                -1  1   1182720  models.common.C3                        [512, 512, 1, False]          
 10                -1  1    131584  models.common.Conv                      [512, 256, 1, 1]              
 11                -1  1         0  torch.nn.modules.upsampling.Upsample    [None, 2, 'nearest']          
 12           [-1, 6]  1         0  models.common.Concat                    [1]                           
 13                -1  1    361984  models.common.C3                        [512, 256, 1, False]          
 14                -1  1     33024  models.common.Conv                      [256, 128, 1, 1]              
 15                -1  1         0  torch.nn.modules.upsampling.Upsample    [None, 2, 'nearest']          
 16           [-1, 4]  1         0  models.common.Concat                    [1]                           
 17                -1  1     90880  models.common.C3                        [256, 128, 1, False]          
 18                -1  1    147712  models.common.Conv                      [128, 128, 3, 2]              
 19          [-1, 14]  1         0  models.common.Concat                    [1]                           
 20                -1  1    296448  models.common.C3                        [256, 256, 1, False]          
 21                -1  1    590336  models.common.Conv                      [256, 256, 3, 2]              
 22          [-1, 10]  1         0  models.common.Concat                    [1]                           
 23                -1  1   1182720  models.common.C3                        [512, 512, 1, False]          
 24      [17, 20, 23]  1    229245  Detect                                  [80, [[10, 13, 16, 30, 33, 23], [30, 61, 62, 45, 59, 119], [116, 90, 156, 198, 373, 326]], [128, 256, 512]]
Model Summary: 283 layers, 7276605 parameters, 7276605 gradients

 time (ms)     GFLOPS     params  module
    180.91       0.00       3520  models.common.Focus
    153.11       0.00      18560  models.common.Conv
    321.00       0.00      18816  models.common.C3
     92.07       0.00      73984  models.common.Conv
    495.51       0.00     156928  models.common.C3
     74.00       0.00     295424  models.common.Conv
    403.86       0.00     625152  models.common.C3
     64.33       0.00    1180672  models.common.Conv
    162.37       0.00     656896  models.common.SPP
    183.09       0.00    1182720  models.common.C3
     37.09       0.00     131584  models.common.Conv
      5.72       0.00          0  torch.nn.modules.upsampling.Upsample
      9.12       0.00          0  models.common.Concat
    218.21       0.00     361984  models.common.C3
     28.29       0.00      33024  models.common.Conv
      6.74       0.00          0  torch.nn.modules.upsampling.Upsample
     12.23       0.00          0  models.common.Concat
    228.79       0.00      90880  models.common.C3
     50.36       0.00     147712  models.common.Conv
      5.35       0.00          0  models.common.Concat
    209.92       0.00     296448  models.common.C3
     43.30       0.00     590336  models.common.Conv
      0.35       0.00          0  models.common.Concat
    248.59       0.00    1182720  models.common.C3
     57.34       0.00     229245  Detect
3291.7ms total

```

### Comparison of Latency between YOLOv5 running on the server and the Raspberry Pi 4

| Params | Modules (Layers) | Time on Google Colab(Server)<br> (with GPU Enabled) | Time on Google Colab(Server)<br> (with GPU Disabled) | Time on Raspberry Pi 4 |
| :---: | :---------: | :-------: | :-----------: | :----------------: |
| 3520 | models.common.Focus | 11.90 | 13.14 | 180.91 |
| 18560 | models.common.Conv  | 8.65 | 8.78 | 153.11 |
| 18816 | models.common.C3 | 15.68 | 16.85| 321.00 |
| 73984 | models.common.Conv  | 6.20 | 7.07 | 92.07 |
| 156928 | models.common.C3  | 20.03 | 22.18 | 495.51 |
| 295424 | models.common.Conv | 5.97 | 6.25 | 74.00 |
| 625152 | models.common.C3 | 17.69 | 18.94 | 403.86 |
| 1180672 | models.common.Conv | 8.36 | 8.16 | 64.33 |
| 656896 | models.common.SPP | 15.80 | 16.75 | 162.37 |
| 1182720 | models.common.C3 | 10.73 | 11.16 | 183.09 |
| 131584 | models.common.Conv | 1.35 | 2.13 | 37.09 |
| 0 | torch.nn.modules.upsampling.Upsample | 0.70 | 0.69 | 5.72 |
| 0 | models.common.Concat | 0.16 | 0.17 | 9.12 |
| 361984 | models.common.C3 | 11.79 | 10.76 | 218.21 |
| 33024 | models.common.Conv | 1.22 | 1.23 | 28.29 |
| 0 | torch.nn.modules.upsampling.Upsample | 1.33 | 1.24 | 6.74 |
| 0 | models.common.Concat | 0.29 | 0.33 | 12.23 |
| 90880 | models.common.C3 | 11.75| 12.38 | 228.79 |
| 147712 | models.common.Conv | 3.47 | 3.37 | 50.36 |
| 0 | models.common.Concat | 0.10| 0.11 | 5.35 |
| 296448 | models.common.C3 | 8.68 | 10.32 | 209.92 |
| 590336 | models.common.Conv | 3.87 | 4.52 | 43.30 |
| 0 | models.common.Concat | 0.04 | 0.02 | 0.35 |
| 1182720 | models.common.C3 | 10.87 | 11.17 | 248.59 |
| 229245| Detect | 5.37 | 5.72 | 57.34 |