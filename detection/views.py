
import cv2

from django.shortcuts import render
from django.core.files.base import ContentFile
from django.core.files.storage import default_storage
from django.views.decorators.http import require_http_methods

from .yolo_service import detect_road_damage


@require_http_methods(["GET", "POST"])
def upload_image(request):

    if request.method == "POST":

        uploaded_image = request.FILES.get("road_image")

        if not uploaded_image:
            return render(request, "detection/upload.html", {
                "error": "Please select an image."
            })

        # Basic file-size protection: maximum 10 MB.
        if uploaded_image.size > 10 * 1024 * 1024:
            return render(request, "detection/upload.html", {
                "error": "Image must be smaller than 10 MB."
            })

        try:
            # Run YOLO on the uploaded image.
            annotated_image, detections = detect_road_damage(
                uploaded_image
            )

            # Convert the annotated OpenCV image into JPEG bytes.
            success, encoded_image = cv2.imencode(
                ".jpg", annotated_image
            )

            if not success:
                raise ValueError("Could not create prediction image.")

            # Save the result image in Django media storage.
            image_name = default_storage.save(
                "detections/prediction.jpg",
                ContentFile(encoded_image.tobytes())
            )

            return render(request, "detection/upload.html", {
                "detections": detections,
                "result_image": default_storage.url(image_name),
                "message": "Prediction completed."
            })

        except Exception as error:
            return render(request, "detection/upload.html", {
                "error": str(error)
            })

    return render(request, "detection/upload.html")
