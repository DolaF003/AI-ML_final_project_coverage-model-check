import os
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Coverage Tool Check', layout='wide')

results = pd.read_csv('results.csv')
results['found'] = (results['recall'] * 100).round(0)
results['flagged'] = (results['fpr'] * 100).round(0)

tool_names = {'Gradient boosting': 'More accurate tool (gradient boosting)',
              'Logistic regression': 'Simpler tool (logistic regression)'}

st.title('Can a coverage prediction tool be reused in another region?')
st.write('These tools guess whether a low-income adult (under 65, earning $30,000 or less) has public '
         'health coverage like Medicaid. Agencies use tools like this to decide who to contact. '
         'This page shows what happens when a tool built in one region is used somewhere else.')
st.caption('"Found" = the share of people who really have coverage that the tool caught. '
           '"Flagged by mistake" = the share of people without coverage that the tool wrongly marked as covered.')

st.sidebar.header('Settings')
built_on = st.sidebar.selectbox('Tool built on data from', ['North', 'South'])
tool = st.sidebar.selectbox('Tool type', list(tool_names.keys()), format_func=lambda m: tool_names[m])
st.sidebar.write('North: MI, MN, PA, WI')
st.sidebar.write('South: GA, AL, LA, KY')

other = 'South' if built_on == 'North' else 'North'
view = results[(results['train_region'] == built_on) & (results['model'] == tool)]

# overall
overall = view[(view['state'] == 'All') & (view['race'] == 'All')].set_index('test_type')
home = overall.loc['Same region']
away = overall.loc['Other region']

st.header(f'1. Built in the {built_on}, used in the {other}')
c1, c2, c3 = st.columns(3)
c1.metric(f'Right overall in the {other}', f"{away['accuracy'] * 100:.0f}%",
          f"{int(round((away['accuracy'] - home['accuracy']) * 100)):+d} points vs home", delta_color='off')
c2.metric(f'Covered people found in the {other}', f"{away['found']:.0f}%",
          f"{int(round(away['found'] - home['found'])):+d} points vs home")
c3.metric(f'Flagged by mistake in the {other}', f"{away['flagged']:.0f}%",
          f"{int(round(away['flagged'] - home['flagged'])):+d} points vs home", delta_color='inverse')

st.subheader("Who's likely to get missed: covered people found, by race (%)")
race = view[(view['state'] == 'All') & (view['race'] != 'All')].copy()
race['where'] = race['test_type'].map({'Same region': f'At home ({built_on})', 'Other region': f'In the {other}'})
chart = race.pivot(index='race', columns='where', values='found')[[f'At home ({built_on})', f'In the {other}']]
st.bar_chart(chart, stack=False)

table = race.pivot(index='race', columns='where', values=['found', 'flagged'])
table.columns = [f"{'Found' if a == 'found' else 'Flagged by mistake'} (%): {b}" for a, b in table.columns]
st.dataframe(table)

st.subheader(f'State by state in the {other}: covered people found (%)')
states = view[(view['test_type'] == 'Other region') & (view['state'] != 'All')]
state_table = states.pivot(index='state', columns='race', values='found')
state_table['Expanded Medicaid'] = states.groupby('state')['expanded'].first().map({1: 'Yes', 0: 'No'})
st.dataframe(state_table)

# tool choice
if os.path.exists('tool_choice_results.csv'):
    choice = pd.read_csv('tool_choice_results.csv')
    choice['found'] = (choice['recall'] * 100).round(0)
    choice['flagged'] = (choice['fpr'] * 100).round(0)
    choice['right'] = (choice['accuracy'] * 100).round(0)

    st.header('2. A Southern agency choosing a tool')
    st.write('Each agency can use its own tool, borrow one from a neighbor with different Medicaid rules, '
             'or borrow the Northern tool. All three are checked on the same families from that agency. '
             'In these results, matching Medicaid rules seemed to matter more than distance.')
    agency = st.selectbox('Agency', ['GA+AL (not expanded)', 'KY+LA (expanded)'])
    order = ['Own tool', 'Neighbor tool', 'Northern tool']
    pick = choice[choice['agency'] == agency]

    summary = pick[pick['race'] == 'All'].set_index('option').loc[order]
    summary = summary[['right', 'found', 'flagged']]
    summary.columns = ['Right overall (%)', 'Covered people found (%)', 'Flagged by mistake (%)']
    st.dataframe(summary)
    st.bar_chart(summary[['Covered people found (%)', 'Flagged by mistake (%)']], stack=False)

    st.subheader('By race')
    races = pick[pick['race'] != 'All'].pivot(index='option', columns='race', values=['found', 'flagged']).loc[order]
    races.columns = [f"{'Found' if a == 'found' else 'Flagged by mistake'} (%): {b}" for a, b in races.columns]
    st.dataframe(races)

st.caption('Data: 2018 American Community Survey through the Folktables package. Race is not given to the tools; '
           'it is only used to check results. These results show patterns and may not explain what causes them.')
