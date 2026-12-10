# What actually changed in the submitted states and code?

These are archived examples, not illustrative generated programs. Numbers below are physical 3D Euclidean errors in centimeters. Paths encode evidence count (`e`), zero-based repeat (`r`), and refinement version.

## Tower: the first improvement is concentrated in one repeat

With two evidence episodes, mean error across four tests changes from v0 to v1 as follows:

| Repeat | v0 | v1 |
|---|---:|---:|
| `e2_r0` | 0.600 | 0.547 |
| `e2_r1` | 0.774 | 0.773 |
| `e2_r2` | 0.959 | 0.303 |

In `e2_r2/layout_017`, the extracted `white_left_far` position changes from `[-0.1940, -0.0300, 0.7880]` to `[-0.1895, -0.0253, 0.7840]` meters. That object's mean future error changes from 0.789 to 0.026 cm.

Across the whole case, initial-estimation error changes from 0.695 to 0.106 cm, future-position error from 0.784 to 0.142 cm, and displacement error from 0.093 to 0.073 cm. This supports a substantial contribution from improved initialization, but does not isolate a causal code-versus-state decomposition: code changed too.

The revised program changes the table-height constant from 0.770 to 0.765 m, adds a `pitch` variable, and computes a pitch-dependent support extent:

```python
def _height(name,o):
    d=_dims(name)
    return d[2]*abs(math.cos(o['pitch']))+d[0]*abs(math.sin(o['pitch']))
```

Source: [v0](../results/build_tower/chains/e2_r2/round_00/predictor.py), [v1](../results/build_tower/chains/e2_r2/round_01/predictor.py), [v0 state](../results/build_tower/chains/e2_r2/round_00/heldout/layout_017/state.json), [v1 state](../results/build_tower/chains/e2_r2/round_01/heldout/layout_017/state.json).

## Toolbox: identical code, a different estimate, a different grasp branch

In `e4_r1`, versions 4 and 5 contain identical predictor code. For `layout_018`, the extracted wrench state changes:

```python
# v4
p = [-0.402, -0.109, 0.759]
a = 0.025
# v5
p = [-0.399, -0.101, 0.759]
a = 0.075
```

The position difference is about 8.5 mm; the orientation difference is about 2.9 degrees. The same generated grasp rule contains:

```python
if name=='wrench':
    if -0.078<y<0.047 and abs(x)<0.037:
        if y < -0.026 or abs(x)>0.029:
            return 0.61,'weak'
        return 0.95-abs(x)*4,'held'
```

At the second closing action (step 142), the relative longitudinal coordinate is 4.775 cm using the v4 state and 4.036 cm using v5. The 4.7 cm threshold rejects the former and accepts the latter. One prediction leaves the wrench near its previous position; the other moves it with the gripper.

The final predicted wrench positions differ by about 21.6 cm. The mean wrench prediction error increases from 2.635 to 9.393 cm. An offline substitution that changes **only the wrench state** in the v4 input reproduces the v5 wrench trajectory. Replaying both saved inputs reproduced their archived predictions exactly.

This localizes the divergence to an input estimate crossing a discrete branch in this predictor. It does not prove the chosen threshold is physically correct, nor that all toolbox failures share this cause.

Source: [identical-code version](../results/store_tools_in_toolbox/chains/e4_r1/round_04/predictor.py), [v4 state](../results/store_tools_in_toolbox/chains/e4_r1/round_04/heldout/layout_018/state.json), [v5 state](../results/store_tools_in_toolbox/chains/e4_r1/round_05/heldout/layout_018/state.json), [offline replay record](../analysis/toolbox_same_code_state_replay.json).
