
import sys
from pathlib import Path

backend_path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(backend_path))

import pydicom

dicom_path = backend_path / "deidentified_chest.dcm"

ds = pydicom.dcmread(str(dicom_path))


def inspect_dates(dataset, location="Main Dataset"):

    for element in dataset:

        if element.VR == "SQ":

            for index, item in enumerate(element.value):
                inspect_dates(
                    item,
                    f"{location} -> {element.keyword}[{index}]"
                )

        elif element.VR in {"DA", "DT", "TM"}:

            print(
                f"Location: {location} | "
                f"Keyword: {element.keyword} | "
                f"VR: {element.VR} | "
                f"Value: {element.value}"
            )


print("DICOM DATE AND TIME ATTRIBUTE INSPECTION\n")

inspect_dates(ds)

print("\nDate and time inspection completed!")
