FIBER METALENS DESIGNER 1.1.0 FOR WINDOWS X64

1. Extract the ZIP to a writable folder. Copy the entire folder when sharing.
2. Double-click Fiber Metalens Designer.exe inside the folder.
3. Enter a cylinder height from 40 through 100 µm in 0.5 µm increments.
4. Select Generate design to view the 50 nm and 500 nm profiles and their
   predicted useful modal efficiencies.
5. Select Save Wuyi SLC. The file contains the cylinder and lens as one solid.
   Keep the geometry audit and manifest created with the SLC.

WUYI SLC SCALE

1 file mm corresponds to 1.8 physical µm in X and Y, and to 10 physical µm
in Z. A 50 µm physical cylinder diameter is encoded as 27.777778 mm.
Each 500 nm physical layer is encoded at 0.05 mm spacing. The receiving
Wuyi workflow supplies the conversion. Standard viewers show file millimetres.

The app runs from this folder with its bundled Python/Tk runtime and trained
CPU model. It needs no separate Python, Anaconda, or WSL installation and
uses no network for inference or SLC export. The displayed efficiencies are
predictions. Live BJJCZ import and printer calibration remain unverified.

Source and releases: https://github.com/ph7klw76/metalensNN
