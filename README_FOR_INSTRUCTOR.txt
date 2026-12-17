FINAL PROJECT — REINFORCEMENT LEARNING
Student: Yousif Ya'asoob Jasim
Title: Combining Experiential Learning and Planning to Improve Taxi Decision-Making
Assigned algorithm: Tabular Dyna-Q
Assigned Gymnasium environment: Taxi-v3

FILES FOR COURSE REVIEW
1. Final_DynaQ_TaxiV3_Yousif.py — complete original implementation of Dyna-Q using Python, Gymnasium and PyTorch tensors.
2. Final_Report.pdf — mathematical formulation, algorithm, experimental procedure, results and analysis.
3. Final_Presentation.pptx — 15-slide class presentation of the project.
4. Results/ — plots of training rewards, evaluation success and training time, plus summary results CSV.

REPRODUCING EXPERIMENTS
Install: python -m pip install "gymnasium==1.2.1" torch matplotlib
Run: python Final_DynaQ_TaxiV3_Yousif.py
Default MODE = "final": planning updates (0, 5, 20), training seeds (42, 123, 2026), 1200 episodes per run and 100 evaluation episodes per run.
The script will create a new timestamped DynaQ_final_Results_* directory with all generated outputs.
This package contains experimental figures and summary data from the previously completed runs. Results on a different CPU may yield different timings.

REFERENCE
Sutton & Barto, Reinforcement Learning: An Introduction, 2nd ed., Chapter 8.
http://incompleteideas.net/book/RLbook2020.pdf
Official Taxi-v3 documentation: https://gymnasium.farama.org/v1.2.1/environments/toy_text/taxi/

Note: optional Live Demo, Q-table checkpoints, reconstruction helpers, private speaking notes, and video are not included. They are not necessary to execute the complete main algorithm. Video recording, if required for submission, should be delivered separately.
