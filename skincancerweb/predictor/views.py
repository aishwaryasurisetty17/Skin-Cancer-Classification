# from django.shortcuts import render
# from django.core.files.storage import FileSystemStorage
# from .inference import predict
# import os


# def home(request):
#     prediction = None
#     image_url = None

#     if request.method == "POST" and request.FILES.get("image"):
#         image = request.FILES["image"]

#         fs = FileSystemStorage()
#         filename = fs.save(image.name, image)
#         image_path = fs.path(filename)
#         image_url = fs.url(filename)

#         prediction = predict(image_path)

#     return render(
#         request,
#         "predictor/index.html",
#         {
#             "prediction": prediction,
#             "image_url": image_url,
#         },
#     )

from django.shortcuts import render
from django.core.files.storage import FileSystemStorage
from .inference import predict


def home(request):
    predictions = None
    image_url = None

    if request.method == "POST" and request.FILES.get("image"):
        image = request.FILES["image"]

        fs = FileSystemStorage()
        filename = fs.save(image.name, image)

        image_path = fs.path(filename)
        image_url = fs.url(filename)

        predictions = predict(image_path)

    return render(
        request,
        "predictor/index.html",
        {
            "predictions": predictions,
            "image_url": image_url,
        },
    )