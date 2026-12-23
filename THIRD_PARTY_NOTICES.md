# Third-party notices

gripstream is licensed under the Apache License 2.0 (see `LICENSE`). It contains the following
material from other projects, under their own licences. Packages that gripstream depends on, and
models and datasets that it downloads, are not part of it and keep their own licences.

## SO-101 arm geometry

- In: `src/gripstream/spaces/robots.json` (`so101`)
- From: `Simulation/SO101/so101_new_calib.urdf` of <https://github.com/TheRobotStudio/SO-ARM100>
- Licence: Apache License 2.0 (see `LICENSE`)
- Changes: only the joint names, types, transforms and axes were kept, converted to JSON.

## ALOHA (ViperX 300) arm geometry

- In: `src/gripstream/spaces/robots.json` (`aloha_left`, `aloha_right`)
- From: `vx300s_left.xml` and `vx300s_right.xml` of <https://github.com/huggingface/gym-aloha>,
  Copyright 2024 The Hugging Face team, Apache License 2.0 (see `LICENSE`), which come from
  <https://github.com/tonyzhaozh/act>, MIT License (below)
- Changes: only the joint names, types, transforms and axes were kept, converted to JSON.

```
MIT License

Copyright (c) 2023 Tony Z. Zhao

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Open X-Embodiment mixture weights

- In: `src/gripstream/vla/recipes.py` (`oxe_magic_soup`, `oxe_magic_soup_plus_minus`)
- From: `prismatic/vla/datasets/rlds/oxe/mixtures.py` of <https://github.com/openvla/openvla>
- Licence: MIT License

```
MIT License

Copyright (c) 2024 Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Turbo colour map

- In: `src/gripstream/depth.py` (the polynomial coefficients)
- From: <https://gist.github.com/mikhailov-work/0d177465a8151eb6ede1768d51d476c7>, Copyright 2019
  Google LLC
- Licence: Apache License 2.0 (see `LICENSE`)
- Changes: evaluated in NumPy instead of GLSL.
