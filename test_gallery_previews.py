import os
import tempfile
import unittest

from PIL import Image

from server_weather_processing import update_gallery_previews


class GalleryPreviewTests(unittest.TestCase):
    def test_newest_first_limited_and_damaged_image_is_skipped(self):
        with tempfile.TemporaryDirectory() as root:
            images, previews = os.path.join(root, "images"), os.path.join(root, "previews")
            os.mkdir(images)
            names = [f"20261224_10{minute:02d}00.jpg" for minute in range(6)]
            for name in names:
                Image.new("RGB", (1600, 1200), "green").save(os.path.join(images, name))
            Image.new("RGB", (100, 100)).save(os.path.join(images, "latest.jpg"))
            with open(os.path.join(images, names[4]), "wb") as handle:
                handle.write(b"damaged")

            self.assertEqual(update_gallery_previews(images, previews, newest=5, limit=3), 2)
            self.assertEqual(sorted(os.listdir(previews)), [names[3], names[5]])
            update_gallery_previews(images, previews, newest=5, limit=3)
            # names[0] is outside the newest five; no temporary files are left.
            self.assertEqual(sorted(os.listdir(previews)), [names[1], names[2], names[3], names[5]])
            with Image.open(os.path.join(previews, names[5])) as preview:
                self.assertEqual(preview.size, (640, 480))


if __name__ == "__main__":
    unittest.main()
