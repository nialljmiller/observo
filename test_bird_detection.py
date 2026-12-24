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
        # Pre-5.0.6 output: species fields come from the image-level prediction.
        self.assertEqual(detections[0]["species_confidence"], 0.9458)
        self.assertEqual(detections[0]["species_prediction_source"], "classifier")
        self.assertEqual(detections[0]["species_taxonomy"], prediction["prediction"])

    def test_speciesnet_per_detection_classification(self):
        # Shape of real SpeciesNet 5.0.6 output (v4.0.3a) for 20261009_051059.jpg.
        taxonomy = "6c09fa63;mammalia;lagomorpha;leporidae;;;rabbit and hare family"
        prediction = {
            "filepath": "/images/20261009_051059.jpg",
            "country": "USA",
            "detections": [
                {
                    "category": "1",
                    "label": "animal",
                    "conf": 0.8121,
                    "bbox": [0.1852, 0.6036, 0.0592, 0.0842],
                    "raw_classifications": {
                        "classes": [
                            "5a565886;mammalia;lagomorpha;leporidae;oryctolagus;cuniculus;european rabbit",
                            "667a4650;mammalia;lagomorpha;leporidae;sylvilagus;floridanus;eastern cottontail",
                        ],
                        "scores": [0.807, 0.1085],
                    },
                    "processed_classification": {
                        "class": taxonomy,
                        "score": 0.9536,
                        "source": "classifier+geofence+rollup_to_family",
                    },
                },
                {"category": "3", "label": "vehicle", "conf": 0.03, "bbox": [0, 0, 1, 1]},
            ],
            "model_version": "4.0.3a",
        }
        detections = speciesnet_detections(prediction, 1000, 1000, 0.55)
        self.assertEqual(detections, [{
            "species": "rabbit",
            "detector_confidence": 0.8121,
            "species_confidence": 0.9536,
            "box": [185, 604, 244, 688],
            "species_model": "speciesnet-4.0.3a",
            "species_prediction_source": "classifier+geofence+rollup_to_family",
            "species_taxonomy": taxonomy,
        }])

    def test_speciesnet_each_detection_keeps_its_own_species(self):
        prediction = {
            "model_version": "4.0.3a",
            "detections": [
                {
                    "category": "1", "conf": 0.9, "bbox": [0, 0, 0.5, 0.5],
                    "processed_classification": {
                        "class": "id;mammalia;cetartiodactyla;cervidae;odocoileus;virginianus;white-tailed deer",
                        "score": 0.97,
                        "source": "classifier",
                    },
                },
                {
                    "category": "1", "conf": 0.7, "bbox": [0.5, 0.5, 0.5, 0.5],
                    "processed_classification": {
                        "class": "id;;;;;;animal", "score": 0.7, "source": "detector",
                    },
                },
            ],
        }
        detections = speciesnet_detections(prediction, 100, 100, 0.55)
        self.assertEqual(
            [(d["species"], d["species_confidence"], d["species_prediction_source"]) for d in detections],
            [("white-tailed_deer", 0.97, "classifier"), ("animal", 0.7, "detector")],
        )

    def test_speciesnet_per_detection_result_takes_precedence(self):
        prediction = {
            "prediction": "id;mammalia;didelphimorphia;didelphidae;didelphis;virginiana;virginia opossum",
            "prediction_score": 0.5,
            "prediction_source": "classifier",
            "detections": [{
                "category": "1", "conf": 0.8, "bbox": [0, 0, 1, 1],
                "processed_classification": {
                    "class": "id;mammalia;lagomorpha;leporidae;;;rabbit and hare family",
                    "score": 0.9,
                    "source": "classifier+geofence+rollup_to_family",
                },
            }],
        }
        detection = speciesnet_detections(prediction, 10, 10, 0.55)[0]
        self.assertEqual(detection["species"], "rabbit")
        self.assertEqual(detection["species_confidence"], 0.9)

    def test_speciesnet_without_any_classification_is_animal(self):
        prediction = {"detections": [{"category": "1", "conf": 0.6, "bbox": [0, 0, 1, 1]}]}
        detections = speciesnet_detections(prediction, 10, 10, 0.55)
        self.assertEqual(detections, [{
            "species": "animal",
            "detector_confidence": 0.6,
            "species_confidence": 0.0,
            "box": [0, 0, 10, 10],
            "species_model": "speciesnet-unknown",
            "species_prediction_source": "unknown",
            "species_taxonomy": "",
        }])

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
