import unittest

from bird_detection import (
    MIN_SPECIES_CONFIDENCE,
    downgrade_uncertain_species,
    speciesnet_common_name,
    speciesnet_detections,
)


class WildlifeSpeciesConfidenceTests(unittest.TestCase):
    def test_speciesnet_common_names_and_safe_rollups(self):
        self.assertEqual(
            speciesnet_common_name("id;mammalia;rodentia;sciuridae;sciurus;carolinensis;eastern gray squirrel"),
            "eastern_gray_squirrel",
        )
        self.assertEqual(speciesnet_common_name("id;mammalia;lagomorpha;leporidae;;;rabbit and hare family"), "rabbit")
        self.assertEqual(speciesnet_common_name("id;;;;;;animal"), "animal")

    def test_speciesnet_detection_conversion_filters_and_scales(self):
        prediction = {
            "prediction": "id;mammalia;didelphimorphia;didelphidae;didelphis;virginiana;virginia opossum",
            "prediction_score": 0.9458,
            "prediction_source": "classifier",
            "model_version": "4.0.3a",
            "detections": [
                {"category": "1", "conf": 0.8, "bbox": [0.1, 0.2, 0.3, 0.4]},
                {"category": "1", "conf": 0.2, "bbox": [0, 0, 1, 1]},
                {"category": "2", "conf": 0.99, "bbox": [0, 0, 1, 1]},
            ],
        }
        detections = speciesnet_detections(prediction, 1000, 500, 0.55)
        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0]["species"], "virginia_opossum")
        self.assertEqual(detections[0]["box"], [100, 100, 400, 300])
        self.assertEqual(detections[0]["species_model"], "speciesnet-4.0.3a")

    def test_weak_species_guess_becomes_animal_and_is_retained_for_audit(self):
        records = [{
            "filename": "rabbit.jpg",
            "detections": [{
                "species": "skunk",
                "species_confidence": MIN_SPECIES_CONFIDENCE - 0.001,
            }],
        }]

        changed = downgrade_uncertain_species(records)

        self.assertEqual(changed, {"rabbit.jpg"})
        self.assertEqual(records[0]["detections"][0]["species"], "animal")
        self.assertEqual(records[0]["detections"][0]["species_candidate"], "skunk")

    def test_supported_species_label_is_retained(self):
        records = [{
            "filename": "rabbit.jpg",
            "detections": [{
                "species": "rabbit",
                "species_confidence": MIN_SPECIES_CONFIDENCE,
            }],
        }]

        changed = downgrade_uncertain_species(records)

        self.assertEqual(changed, set())
        self.assertEqual(records[0]["detections"][0]["species"], "rabbit")

    def test_generic_animal_is_not_changed(self):
        records = [{
            "filename": "unknown.jpg",
            "detections": [{"species": "animal", "species_confidence": 0.0}],
        }]

        self.assertEqual(downgrade_uncertain_species(records), set())


if __name__ == "__main__":
    unittest.main()
