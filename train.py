## THIS FILE WILL TRAIN AND SAVE MODELS


from Dataset.Preprossing import DataPreprocessing
from Models.Logistic_model import LogisticModel
from Models.Knn_model import KnnModel
from Models.RandomForestClassifier import RandomForestModel
from Models.SVM_model import SVMModel

def main():
    # print("LOADING AND PREPROCRDDING DATASET")
    X_train,X_test,y_train,y_test=DataPreprocessing.load_and_preprocess()
    
    # print(X_train.shape)
    # print(y_train.shape)
    # print(X_test.shape)
    # print(y_test.shape)
    
    Lr_model=LogisticModel.train_logistic(X_train, y_train, X_test, y_test)
    Knn_model=KnnModel.train_knn(X_train, y_train, X_test, y_test)
    Random_Forest_Model=RandomForestModel.train_randomforest(X_train, y_train, X_test, y_test)
    SVM_model = SVMModel.train_svm(X_train,X_test,y_train,y_test)
    
if __name__ == "__main__":
    main()
    

