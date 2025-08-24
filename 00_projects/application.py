from flask import Flask,request,jsonify,render_template,url_for
import pickle 
import numpy as np 
import pandas as pd 
from sklearn.preprocessing import StandardScaler 

application = Flask(__name__)
app = application

## import ridge regressor and standard scaler pickle 
ridge_model = pickle.load(open(r'C:\Users\shrey\project\projects_krish_naik\00_projects\models\ridge.pkl','rb'))
standard_scaler = pickle.load(open(r'C:\Users\shrey\project\projects_krish_naik\00_projects\models\scaler.pkl','rb'))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predictdata',methods=['GET','POST'])
def predict_datapoint():
    if request.method =='POST':
        ## every variable should be match 
        Temperature = float(request.form.get('Temperature'))
        RH = float(request.form.get('RH'))
        Ws = float(request.form.get('Ws'))
        Rain = float(request.form.get('Rain'))
        FFMC = float(request.form.get('FFMC'))
        DMC = float(request.form.get('DMC'))
        ISI = float(request.form.get('ISI'))
        CLasses = float(request.form.get('Classes'))
        Region = float(request.form.get('Region'))

        new_data_scaled=standard_scaler.transfrom([[Temperature,RH,Ws,Rain,FFMC,DMC,ISI,CLasses,Region]])
        result = ridge_model.predict(new_data_scaled)

        return render_template('home.html',results=result[0])

    else:
        return render_template('home.html')


if __name__ =="__main__":
    app.run(host='0.0.0.0')