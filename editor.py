"""Interactive editor (browser GUI, local GPU): select voxels, regions or materials and edit R, S or density.

python editor.py --run RUN_FOLDER  # then open http://localhost:8080
python editor.py --bundle FOLDER   # an editor bundle (no dataset needed)
"""

from igrid.edit.gui import main

if __name__ == '__main__':
    main()
