from flask import Flask, render_template, request
import pickle
import numpy as np
import warnings

# Suppress sklearn version warnings
warnings.filterwarnings('ignore', category=UserWarning)

app = Flask(__name__)

# Load the saved model
with open('model.pkl', 'rb') as model_file:
    model = pickle.load(model_file)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        form = request.form
        
        # Numeric features
        age = float(form['Age'])
        daily_rate = float(form['DailyRate'])
        distance_from_home = float(form['DistanceFromHome'])
        education = float(form['Education'])
        employee_number = float(form['EmployeeNumber'])
        environment_satisfaction = float(form['EnvironmentSatisfaction'])
        gender = float(form['Gender'])
        hourly_rate = float(form['HourlyRate'])
        job_involvement = float(form['JobInvolvement'])
        job_level = float(form['JobLevel'])
        job_satisfaction = float(form['JobSatisfaction'])
        monthly_income = float(form['MonthlyIncome'])
        monthly_rate = float(form['MonthlyRate'])
        num_companies_worked = float(form['NumCompaniesWorked'])
        overtime = float(form['OverTime'])
        percent_salary_hike = float(form['PercentSalaryHike'])
        performance_rating = float(form['PerformanceRating'])
        relationship_satisfaction = float(form['RelationshipSatisfaction'])
        stock_option_level = float(form['StockOptionLevel'])
        total_working_years = float(form['TotalWorkingYears'])
        training_times_last_year = float(form['TrainingTimesLastYear'])
        work_life_balance = float(form['WorkLifeBalance'])
        years_at_company = float(form['YearsAtCompany'])
        years_in_current_role = float(form['YearsInCurrentRole'])
        years_since_last_promotion = float(form['YearsSinceLastPromotion'])
        years_with_curr_manager = float(form['YearsWithCurrManager'])
        
        # Categorical values
        business_travel = form['BusinessTravel']
        department = form['Department']
        education_field = form['EducationField']
        job_role = form['JobRole']
        marital_status = form['MaritalStatus']
        
        # One-hot encode BusinessTravel
        non_travel = 1 if business_travel == 'Non-Travel' else 0
        travel_frequently = 1 if business_travel == 'Travel_Frequently' else 0
        travel_rarely = 1 if business_travel == 'Travel_Rarely' else 0
        
        # One-hot encode Department
        dept_hr = 1 if department == 'Human Resources' else 0
        dept_rd = 1 if department == 'Research & Development' else 0
        dept_sales = 1 if department == 'Sales' else 0
        
        # One-hot encode EducationField
        edu_hr = 1 if education_field == 'Human Resources' else 0
        edu_life_sciences = 1 if education_field == 'Life Sciences' else 0
        edu_marketing = 1 if education_field == 'Marketing' else 0
        edu_medical = 1 if education_field == 'Medical' else 0
        edu_other = 1 if education_field == 'Other' else 0
        edu_technical = 1 if education_field == 'Technical Degree' else 0
        
        # One-hot encode JobRole
        job_healthcare_rep = 1 if job_role == 'Healthcare Representative' else 0
        job_hr = 1 if job_role == 'Human Resources' else 0
        job_lab_tech = 1 if job_role == 'Laboratory Technician' else 0
        job_manager = 1 if job_role == 'Manager' else 0
        job_manufacturing_dir = 1 if job_role == 'Manufacturing Director' else 0
        job_research_dir = 1 if job_role == 'Research Director' else 0
        job_research_scientist = 1 if job_role == 'Research Scientist' else 0
        job_sales_exec = 1 if job_role == 'Sales Executive' else 0
        job_sales_rep = 1 if job_role == 'Sales Representative' else 0
        
        # One-hot encode MaritalStatus
        status_divorced = 1 if marital_status == 'Divorced' else 0
        status_married = 1 if marital_status == 'Married' else 0
        status_single = 1 if marital_status == 'Single' else 0
        
        # Build feature array in EXACT order model expects
        features = [
            age, daily_rate, distance_from_home, education, employee_number,
            environment_satisfaction, gender, hourly_rate, job_involvement,
            job_level, job_satisfaction, monthly_income, monthly_rate,
            num_companies_worked, overtime, percent_salary_hike, performance_rating,
            relationship_satisfaction, stock_option_level, total_working_years,
            training_times_last_year, work_life_balance, years_at_company,
            years_in_current_role, years_since_last_promotion, years_with_curr_manager,
            # BusinessTravel one-hot
            non_travel, travel_frequently, travel_rarely,
            # Department one-hot
            dept_hr, dept_rd, dept_sales,
            # EducationField one-hot
            edu_hr, edu_life_sciences, edu_marketing, edu_medical, edu_other, edu_technical,
            # JobRole one-hot
            job_healthcare_rep, job_hr, job_lab_tech, job_manager, job_manufacturing_dir,
            job_research_dir, job_research_scientist, job_sales_exec, job_sales_rep,
            # MaritalStatus one-hot
            status_divorced, status_married, status_single
        ]
        
        final_input = np.array(features).reshape(1, -1)
        prediction = model.predict(final_input)[0]
        result = "Likely to Leave" if prediction == 1 else "Not Likely to Leave"
        return render_template('result.html', prediction_text=result)
    except Exception as e:
        return f"Error: {e}"

if __name__ == '__main__':
    app.run(debug=True)
