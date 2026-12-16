**Problem and Audience**
When a home is listed with Northbridge brokerage, the manager want to get a sale price estimate so he can support discussions with the buyer. He also wants an early warning on listing that will not sell in 30 days, so the team can follow up on that proerty

**Data and my contribution**
-Dataset: 1500 listings, every home was sold, every row has information for that house.
-Predictors: only information that was known on listing day.
-My work: I used the help of AI for the code and analyzed everything by myself.

**AI use**
Ai was used for coding assistance, debugging, and organizing the Python code. I used the previous classwork to make the ai understand the type code I needed. I feel that this also trained the ai an the type of analysis that needs to be done. while the code gave results i made sure it was  defensible, reliable, explainable, and reproducible.   

**Analysis and evidence**
-Split: The data was split 60% training/ 20% validation / 20% test listings. All tuning used the validation set. The test set was used once at the end.
-Models: I compared 10 regression models and 10 classifiers(Lasso, random forest and gradient boosting, against simple baselines.)
-Metrics: RMSE and MAE for price. AUC and sensitivity for the 30day outcome, because missing a slow listing can make a huge change.

**Recommendation and limitations**
•	If you can look at 2/3rds of the listings then it should simply apply the flag and it will find 9/10 of the slow listings.
•	The estimated price should only be used as a guide while meeting with buyers.
•	Look over one season and compare the reviewed listing for one season with the ones that were not reviewed.
•	If there is less time to review, review only the highest risk listing.

**Reproducibility**
Data: Northbridge_Home_Listings_Synthetic.csv was used and this was given as part of the exam.
Tools: Python was used with pandas, NumPy, scikit-learn and Matplotlib
Outputs: Graphs, Diagrams, and comparison tables.
