"""Turn your own photos or a video into a training dataset: COLMAP poses, SAM 2 object mask, resized images.

    python capture.py --mode object --images photos/ --scene mug # around an object -> train.py --dataset real_object
    python capture.py --mode llff --images photos/ --scene wall # forward-facing -> train.py --dataset real_llff

See docs/capture.md for how to shoot the photos.
"""

from igrid.capture.run import main

if __name__ == '__main__':
    main()
