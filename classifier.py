"""
classifier.py

Purpose:
---------
This file implements a custom Resume Classifier that predicts
the category of a resume using:

1. TF-IDF Vectorization
2. Category Centroids
3. Cosine Similarity

Unlike traditional machine learning classifiers
(Logistic Regression, SVM, Random Forest),
this approach creates an average vector representation
for each category and compares new resumes against them.

Workflow:
----------

Training:

Resume Text
      ↓
TF-IDF Vectorization
      ↓
Group by Category
      ↓
Compute Mean Vector (Centroid)
      ↓
Store category profiles


Prediction:

New Resume
      ↓
TF-IDF Transform
      ↓
Cosine Similarity
      ↓
Best matching category


Advantages:
-----------
- Fast
- Lightweight
- Interpretable
- Easy to update
"""


# ==========================================
# Imports
# ==========================================


# Numerical operations
import numpy as np


# Dataframe handling
import pandas as pd


# Automatically creates empty list values
from collections import defaultdict


# Convert text to TF-IDF vectors
from sklearn.feature_extraction.text import TfidfVectorizer


# Measure vector similarity
from sklearn.metrics.pairwise import cosine_similarity



# ==========================================
# Resume Classifier
# ==========================================

class ResumeClassifier:

    """
    Resume category classifier.

    Uses:

    TF-IDF
        +
    Category centroid averaging
        +
    Cosine similarity

    Example categories:

    - Data Science
    - Java Developer
    - Web Designing
    - HR
    - DevOps
    """



    # ======================================
    # Constructor
    # ======================================

    def __init__(
            self,
            max_features=10000,
            ngram_range=(1,2)
    ):


        """
        Initialize classifier settings.


        Parameters
        ----------

        max_features:int

            Maximum number of words
            in vocabulary.


        ngram_range:tuple

            Controls word combinations.


            (1,1)
                single words only

            Example:

                machine
                learning


            (1,2)
                unigrams + bigrams

            Example:

                machine
                learning
                machine learning
        """


        # Save settings

        self.max_features=max_features

        self.ngram_range=ngram_range



        # ==================================
        # TF-IDF object
        # ==================================

        self._tfidf=TfidfVectorizer(

            # keep top important words
            max_features=max_features,

            # use word combinations
            ngram_range=ngram_range,

            # logarithmic term frequency
            sublinear_tf=True
        )


        """
        sublinear_tf=True

        Instead of:

        TF=100


        Uses:

        1+log(TF)

        This prevents very frequent words
        from dominating vectors.
        """



        # ==================================
        # Store category vectors
        # ==================================

        self._category_centroids={}


        """
        Example:

        {

          "Data Science":[0.2,0.4,0.8...]

          "Java":[0.1,0.5,0.2...]

        }
        """


        # list of category names
        self._categories=[]


        # indicates model trained
        self._fitted=False



    # ======================================
    # Training
    # ======================================

    def fit(
            self,
            df,
            text_col="processed_resume",
            label_col="Category"
    ):



        """
        Train classifier.


        Parameters
        ----------

        df : DataFrame

            Resume dataset


        text_col:str

            Column containing resume text


        label_col:str

            Category labels



        Returns
        -------

        self


        Example:

        model.fit(df)
        """


        # ==================================
        # Extract text data
        # ==================================

        texts=(
            df[text_col]
            .fillna("")
            .tolist()
        )


        """
        fillna("")

        Replace missing values
        with empty strings.

        Prevents:

        NaN processing errors
        """



        # Extract labels

        labels=df[
            label_col
        ].tolist()



        # ==================================
        # TF-IDF vectorization
        # ==================================

        X=self._tfidf.fit_transform(
            texts
        )


        """
        fit_transform():

        Step1:
        Learn vocabulary

        Step2:
        Convert text→vectors


        Output:

        Sparse matrix


        Example:


              Python SQL Java

        Doc1    .8     .4   .0

        Doc2    .0     .1   .7

        """


        # ==================================
        # Group resumes by category
        # ==================================

        groups=defaultdict(list)



        # enumerate returns:

        # (0,"Data Science")
        # (1,"Java")

        for idx,cat in enumerate(labels):


            groups[
                cat
            ].append(idx)



        """
        Result:

        {

         "Data Science":[0,3,5]

         "Java":[1,2]

        }
        """


        # ==================================
        # Compute category centroids
        # ==================================

        for cat,indices in groups.items():



            # extract rows for category

            category_matrix=X[indices]



            """
            Example:

            Data Science resumes

            [resume1
             resume2
             resume3]
            """



            # compute mean vector

            centroid=np.asarray(

                category_matrix.mean(
                    axis=0
                )

            ).flatten()



            """
            Mean formula:

            centroid=
            average(vector1+vector2...)


            Mathematical:

            C=(1/N)ΣXi
            """



            # save category profile

            self._category_centroids[
                cat
            ]=centroid



        # ==================================
        # Save categories
        # ==================================

        self._categories=sorted(

            self._category_centroids
            .keys()
        )



        # model trained
        self._fitted=True



        # allows chaining

        return self



    # ======================================
    # Predict one category
    # ======================================

    def predict(self,text):


        """
        Return best category.


        Example:

        Input:

        Python TensorFlow SQL


        Output:

        Data Science
        """


        # reuse topK method

        top=self.predict_topk(
            text,
            k=1
        )


        return top[0]["category"]



    # ======================================
    # Top K predictions
    # ======================================

    def predict_topk(
            self,
            text,
            k=5
    ):



        """
        Return top categories.


        Example:


        [

        {"category":"DS",
         "score":0.91},

        {"category":"AI",
         "score":0.84}

        ]
        """


        # ensure trained

        self._check_fitted()



        # ==================================
        # Convert text to vector
        # ==================================

        vec=self._tfidf.transform(
            [text]
        )


        """
        transform()

        Uses existing vocabulary


        IMPORTANT:

        NOT fit_transform()

        because model already trained
        """



        scores={}



        # ==================================
        # Compare with all categories
        # ==================================

        for cat,centroid in (

            self._category_centroids
            .items()
        ):



            sim=cosine_similarity(

                vec,

                centroid.reshape(
                    1,-1
                )

            )[0][0]



            """
            reshape(1,-1)

            converts:

            [1,2,3]

            into:

            [[1,2,3]]


            sklearn requires 2D input
            """



            scores[
                cat
            ]=float(sim)



        """
        Example:

        {

        "Java":0.91

        "DS":0.72

        "HR":0.21

        }
        """



        # ==================================
        # Sort descending
        # ==================================

        sorted_cats=sorted(

            scores.items(),

            key=lambda x:x[1],

            reverse=True
        )



        # ==================================
        # Return top K
        # ==================================

        return[

            {

            "category":cat,

            "score":score

            }

            for cat,score

            in sorted_cats[:k]
        ]



    # ======================================
    # Return category names
    # ======================================

    def get_categories(self):


        """
        Returns:

        List of category names
        """


        self._check_fitted()


        return self._categories



    # ======================================
    # Ensure model trained
    # ======================================

    def _check_fitted(self):


        """
        Prevent prediction before fit()
        """


        if not self._fitted:


            raise RuntimeError(

                "Call fit() before using predict()."

            )



    # ======================================
    # Object representation
    # ======================================

    def __repr__(self):


        """
        Controls printing object.


        Example:

        ResumeClassifier(
            max_features=10000,
            ngram_range=(1,2),
            categories=15
        )
        """


        if self._fitted:

            n=len(self._categories)

        else:

            n="?"


        return(

            f"ResumeClassifier("

            f"max_features="
            f"{self.max_features}, "

            f"ngram_range="
            f"{self.ngram_range}, "

            f"categories="
            f"{n}"

            f")"
        )