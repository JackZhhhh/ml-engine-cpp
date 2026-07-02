import urllib.request
urllib.request.urlretrieve(
    "https://raw.githubusercontent.com/nothings/stb/master/stb_image.h",
    "include/stb_image.h"
)
print("Downloaded stb_image.h")