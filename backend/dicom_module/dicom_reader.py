
import pydicom
import matplotlib.pyplot as plt


# Function to read DICOM file
def read_dicom(file_path):

    try:
        # Read DICOM file
        ds = pydicom.dcmread(file_path)

        # Check whether pixel data exists
        if "PixelData" not in ds:
            raise ValueError("DICOM file has no image data")

        # Extract image pixels
        image = ds.pixel_array

        # Display basic metadata
        print("DICOM file successfully read!")
        print("Modality:", getattr(ds, "Modality", "Unknown"))
        print("Image Rows:", ds.Rows)
        print("Image Columns:", ds.Columns)
        print("Image Shape:", image.shape)

        return ds, image

    except Exception as e:
        print("Error reading DICOM:", str(e))
        return None, None


# Function to display X-ray
def display_dicom(image):

    if image is None:
        print("No image available")
        return

    plt.imshow(image, cmap="gray")
    plt.title("DICOM Medical Image")
    plt.axis("off")
    plt.show()
