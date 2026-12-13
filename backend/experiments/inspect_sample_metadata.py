
import pydicom

path = "backend/gdcm-CR-MONO1-10-chest.dcm"

ds = pydicom.dcmread(path)

print("\nDICOM FILE INFORMATION")
print("----------------------")

tags = [
    "Modality",
    "BodyPartExamined",
    "ViewPosition",
    "ImageType",
    "Rows",
    "Columns",
    "BitsAllocated",
    "BitsStored",
    "PhotometricInterpretation",
    "BurnedInAnnotation",
    "Manufacturer",
    "SOPClassUID",
    "RescaleSlope",
    "RescaleIntercept",
    "RescaleType",
    "WindowCenter",
    "WindowWidth",
    "VOILUTSequence",
    "PresentationLUTShape",
    "PixelPaddingValue"
]

for tag in tags:
    print(f"{tag}: {getattr(ds, tag, 'Not available')}")

print("\nPIXEL INFORMATION")
print("-----------------")

if hasattr(ds, "PixelData"):
    image = ds.pixel_array
    print("Pixel shape:", image.shape)
    print("Pixel dtype:", image.dtype)
    print("Minimum:", image.min())
    print("Maximum:", image.max())
    print("Unique pixel values:", len(set(image.flatten()[::100])))
else:
    print("No pixel data found")
