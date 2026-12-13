
import pydicom

files = [
    "backend/gdcm-CR-MONO1-10-chest.dcm",
    "backend/deidentified_chest.dcm"
]

tags = [
    "Modality",
    "BodyPartExamined",
    "ViewPosition",
    "ImageType",
    "Rows",
    "Columns",
    "PhotometricInterpretation",
    "BitsStored",
    "BurnedInAnnotation",
    "SOPClassUID"
]

for path in files:
    print("\n" + "=" * 55)
    print("FILE:", path)
    print("=" * 55)

    try:
        ds = pydicom.dcmread(path)

        for tag in tags:
            print(f"{tag}: {getattr(ds, tag, 'Not available')}")

        if hasattr(ds, "PixelData"):
            image = ds.pixel_array
            print("Pixel shape:", image.shape)
            print("Pixel minimum:", image.min())
            print("Pixel maximum:", image.max())
        else:
            print("PixelData: Missing")

    except Exception as error:
        print("ERROR:", error)
