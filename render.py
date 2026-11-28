"""Render a trained run: orbit videos and test-view images of RGB, reflectance, shading, residual and material labels.

python render.py outputs/lego                                         # -> <run>/render/{videos,test}
python render.py weights/llff/fern --data data/nerf_llff_data/fern    # released weights
"""

from igrid.render import main

if __name__ == '__main__':
    main()
