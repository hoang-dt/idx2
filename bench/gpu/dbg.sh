#!/bin/bash
export PATH=/usr/local/cuda-13.1.0/bin:$PATH
nsys stats --force-export=true -r cuda_gpu_trace -f csv /tmp/idx2bench/nsys/t.nsys-rep 2>&1 | head -4 | cut -c1-200
ls -la /tmp/idx2bench/nsys/
tail -3 /tmp/idx2bench/nsys/tout.txt | cut -c1-200
