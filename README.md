# FurEver Fund

AI sponsorship tool for animal shelters, built for the Kaggle hackathon **PetFinder.my – AI Fur Good**.

- **Stay model**: XGBoost survival model (interval-censored AFT) + long-stay classifier trained on PetFinder.my Adoption Prediction data, evaluated with 5 folds grouped by rescuer.
- **Photo coach**: MobileNetV3-Small embeddings + linear heads trained on PetFinder.my Pawpularity photos, run in the browser with ONNX Runtime Web.
- Everything runs client-side: static hosting, no server, no paid API.

Author: Dr MVOGO ELOUNDOU Guy Dieudonné.
