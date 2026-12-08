import pandas as pd
import streamlit as st

st.set_page_config(page_title='Coverage Model Check', layout='wide')

results = pd.read_csv('results.csv')

st.title('Does a coverage model work in a new region?')
st.write('This model predicts who has public health coverage (like Medicaid) among adults under 65 '
         'earning $30,000 or less, using 2018 Census survey data. Pick where it was trained and see '
         'how it does at home, in the other region, and for each racial group.')

st.sidebar.header('Settings')
train_region = st.sidebar.selectbox('Trained on', ['North', 'South'])
model = st.sidebar.selectbox('Model', sorted(results['model'].unique(), reverse=True))
st.sidebar.write('North: MI, MN, PA, WI')
st.sidebar.write('South: GA, AL, LA, KY')

other = 'South' if train_region == 'North' else 'North'
view = results[(results['train_region'] == train_region) & (results['model'] == model)]

# overall numbers
overall = view[(view['state'] == 'All') & (view['race'] == 'All')].set_index('test_type')
home = overall.loc['Same region']
away = overall.loc['Other region']

st.subheader('Overall: home vs ' + other)
c1, c2, c3 = st.columns(3)
c1.metric('Accuracy in ' + other, f"{away['accuracy']:.3f}", f"{away['accuracy'] - home['accuracy']:+.3f} vs home")
c2.metric('F1 in ' + other, f"{away['f1']:.3f}", f"{away['f1'] - home['f1']:+.3f} vs home")
c3.metric('Recall in ' + other, f"{away['recall']:.3f}", f"{away['recall'] - home['recall']:+.3f} vs home")

# by race
st.subheader('Recall by race')
st.caption('Recall is the share of people who really have public coverage that the model finds.')
race = view[(view['state'] == 'All') & (view['race'] != 'All')]
recall_chart = race.pivot(index='race', columns='test_type', values='recall')[['Same region', 'Other region']]
st.bar_chart(recall_chart, stack=False)

table = race.pivot(index='race', columns='test_type', values=['recall', 'fpr', 'n'])
table.columns = [f'{a} ({b})' for a, b in table.columns]
st.dataframe(table.round(3))

gap_home = race[race['test_type'] == 'Same region']['recall']
gap_away = race[race['test_type'] == 'Other region']['recall']
st.write(f"Recall gap between groups: {gap_home.max() - gap_home.min():.3f} at home, "
         f"{gap_away.max() - gap_away.min():.3f} in the {other}.")

# by state
st.subheader('State by state in the ' + other)
states = view[(view['test_type'] == 'Other region') & (view['state'] != 'All')]
state_table = states.pivot(index='state', columns='race', values='recall')
state_table['Black minus White'] = state_table['Black'] - state_table['White']
state_table['Expanded Medicaid'] = states.groupby('state')['expanded'].first().map({1: 'Yes', 0: 'No'})
st.dataframe(state_table.round(3))
st.bar_chart(state_table['All'])

st.caption('Data: American Community Survey 2018 through the Folktables package. '
           'Race is not a model input; it is only used to check results.')
