# FurEver Fund

AI sponsorship tool for animal shelters, built for the Kaggle hackathon **PetFinder.my – AI Fur Good**.

**Live demo:** https://furever-fund.vercel.app

## What it does
- **For shelters:** enter a pet's profile to get its expected days to adoption, its risk of still waiting at day 100, a sponsorship goal that covers its care until then, and the listing changes most associated with faster adoption.
- **Photo coach:** score listing photos, flag common problems (blur, bars, person in frame, text...) and pick the best cover photo. Photos never leave the device.
- **For donors:** pets ranked by need, with goals and (simulated) pledges.

## Models
| Model | Data | Validation | Result |
|---|---|---|---|
| Interval-censored XGBoost AFT (days to adoption) | PetFinder.my Adoption Prediction, 14,993 listings | 5 folds grouped by rescuer | C-index 0.680, quadratic kappa 0.39 |
| XGBoost long-stay classifier (not adopted at day 100) | same | same | AUC 0.766 (logistic baseline 0.694), well calibrated |
| MobileNetV3-Small + ridge (appeal score) | PetFinder.my Pawpularity, 9,912 photos | 5-fold CV | RMSE 19.4 (mean baseline 20.6) |
| MobileNetV3-Small + logistic heads (12 photo flags) | same | 5-fold CV | AUC 0.62–0.99 |
| Appeal score of the first photo vs. long stay | 14,652 Adoption listings with a photo | 5 folds grouped by rescuer | AUC 0.60; still significant at equal age, species and photo count |

| Stay classifier + appeal of the first photo | 14,993 listings | 5 folds grouped by rescuer | AUC 0.771 vs 0.766 without the photo (better in 4 of 5 folds) |

The deployed stay models use no text sentiment (the browser cannot compute it); dropping it changes AUC from 0.767 to 0.766.

Training notebooks: [`notebooks/`](notebooks/) (run on Kaggle with the hackathon data).

## Architecture and cost
Static site; all inference in the browser (XGBoost trees evaluated in JavaScript, image network with ONNX Runtime Web). No server, no paid API: about 20 MB downloaded once per visitor, USD 0 hosting on a free static host.

## Files
- `index.html`, `models.js`: the app and the in-browser model evaluator
- `models/`: exported models (the ONNX network is stored base64-encoded in JSON)
- `ort/`: ONNX Runtime Web 1.20.1 (MIT, Microsoft)

## License
Code: MIT. Model files are derived from PetFinder.my data provided for this competition and are subject to its data terms.

Author: Dr MVOGO ELOUNDOU Guy Dieudonné
