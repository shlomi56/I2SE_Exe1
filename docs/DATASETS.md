# Sample Datasets

The volumes and plane files in `data/`. Each picture shows axial, coronal, sagittal and oblique slices. See the [README](../README.md#sample-data) for a short overview.

| Memory in the server (Apple GPU) | Per volume | Together |
| :--- | ---: | ---: |
| 4 volumes of 256 x 256 x 130 | 17.6 MB | 70 MB |
| 4 volumes of 500 x 500 x 500 | 253.0 MB | 1,012 MB |
| **All 8** | | **1,082 MB** |

Each volume counts with one copy in main memory and one for the GPU.

## 1. Biscuit Cake
<img width="1760" height="506" alt="biscuit_cake" src="https://github.com/user-attachments/assets/db6d4822-0951-46d1-9078-08ab6acaf1ab" />

* **File:** `biscuit_cake.nrrd` (planes: `biscuit_cake.csv`, 120)
* **Dimensions:** 256 x 256 x 130
* **Voxel Size:** 1 x 1 x 1.3 mm
* **Type:** uint16

---

## 2. Swiss Roll
<img width="1760" height="506" alt="swiss_roll" src="https://github.com/user-attachments/assets/4d779254-db09-4fae-aeb2-919ed991d8f8" />

* **File:** `swiss_roll.nrrd` (planes: `swiss_roll.csv`, 120)
* **Dimensions:** 256 x 256 x 130
* **Voxel Size:** 1.1 x 1.1 x 1.43 mm
* **Type:** uint32

---

## 3. Onion
<img width="1760" height="506" alt="onion" src="https://github.com/user-attachments/assets/c2422155-1c79-470f-aa42-7bc5d52cf850" />

* **File:** `onion.nrrd` (planes: `onion.csv`, 120)
* **Dimensions:** 256 x 256 x 130
* **Voxel Size:** 0.55 x 0.55 x 0.715 mm
* **Type:** uint8

---

## 4. Croissant
<img width="1760" height="506" alt="croissant" src="https://github.com/user-attachments/assets/08b385c4-4884-4404-aa80-3c9c6d57a0a0" />

* **File:** `croissant.nrrd` (planes: `croissant.csv`, 100)
* **Dimensions:** 500 x 500 x 500
* **Voxel Size:** 0.37 x 0.37 x 0.37 mm
* **Type:** uint8

---

## 5. MR Head
<img width="1760" height="506" alt="MRHead_1" src="https://github.com/user-attachments/assets/a55cd669-ba34-4523-826f-7156f7421127" />

* **File:** `MRHead_1.nrrd` (planes: `head.csv`, 280)
* **Dimensions:** 256 x 256 x 130
* **Voxel Size:** 1 x 1 x 1.3 mm
* **Type:** int16

---

## 6. Nautilus
<img width="1760" height="506" alt="nautilus" src="images/nautilus.png" />

A chambered shell: the sagittal slice shows the spiral.

* **File:** `nautilus.nrrd` (no planes file; the server generates 500 axial slices)
* **Dimensions:** 500 x 500 x 500
* **Voxel Size:** 0.37 x 0.37 x 0.37 mm
* **Type:** uint8 (synthetic)

---

## 7. Pomegranate
<img width="1760" height="506" alt="pomegranate" src="images/pomegranate.png" />

Seeds in chambers inside a rind.

* **File:** `pomegranate.nrrd` (no planes file; the server generates 500 axial slices)
* **Dimensions:** 500 x 500 x 500
* **Voxel Size:** 0.37 x 0.37 x 0.37 mm
* **Type:** uint8 (synthetic)

---

## 8. Gyroid Bone
<img width="1760" height="506" alt="gyroid_bone" src="images/gyroid_bone.png" />

A gyroid lattice in a round shell, with nested rings in the centre.

* **File:** `gyroid_bone.nrrd` (no planes file; the server generates 500 axial slices)
* **Dimensions:** 500 x 500 x 500
* **Voxel Size:** 0.37 x 0.37 x 0.37 mm
* **Type:** uint8 (synthetic)

---

## Extra plane files

* **`croissant.csv`** also fits volumes 6 to 8, which have the same size and orientation. The web UI selects it for them; use it in the CLI too.
* **`edge_cases.csv`**: 16 rows for the 256 x 256 x 130 volumes. 8 are rendered, including an oblique plane, planes partly and completely outside the volume, and a plane without area. The other 8 are skipped: 4 have invalid geometry and 4 are unreadable. Comments in the file explain each row.
* **`lecturer_example.csv`**: 4 rows, of which 2 are skipped. Line 4 is a triangle that is not isosceles. Line 5 is a trapezoid whose legs differ (300 and 400) when its points are read in the order `a1, a2, b, c`, which this project uses.
