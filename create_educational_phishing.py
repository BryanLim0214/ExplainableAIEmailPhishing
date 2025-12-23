import pandas as pd
import os

# Create directory for saving the data if it doesn't exist
os.makedirs('data', exist_ok=True)

# Create synthetic educational phishing examples
educational_phishing = [
    {
        'content': 'Subject: Civic Learning Week Registration Confirmation\n\nDear Student,\n\nThank you for registering for Civic Learning Week. To confirm your participation, please click the following link to verify your information: https://civic-learning-verify.com/confirm\n\nRegards,\nCivic Learning Team',
        'label': 1  # 1 for phishing
    },
    {
        'content': 'Subject: Important Update: Educational Resources Access\n\nDear Faculty Member,\n\nOur educational resources portal has been updated. Please log in to access the new materials: https://edu-resources-portal.net/login\n\nEducational Resources Team',
        'label': 1
    },
    {
        'content': 'Subject: Student Workshop Registration Deadline Extended\n\nThe deadline for the upcoming student workshops has been extended. Please update your registration information here: https://student-workshops.org/update\n\nStudent Affairs Office',
        'label': 1
    },
    {
        'content': 'Subject: Civic Engagement Certificate Program\n\nYou have been selected for our Civic Engagement Certificate Program. Click here to accept your nomination and begin the enrollment process: https://civic-cert-program.com/enroll\n\nOffice of Civic Engagement',
        'label': 1
    },
    {
        'content': 'Subject: Educational Conference - Confirm Your Attendance\n\nDear Participant,\n\nPlease confirm your attendance at the upcoming Educational Conference by clicking this link: https://edu-conference-confirm.net/verify\n\nConference Organizing Committee',
        'label': 1
    },
    {
        'content': 'Subject: Learning Management System Password Reset\n\nYour Learning Management System password needs to be reset. Please click here to set a new password: https://lms-password-reset.com/new-password\n\nLMS Support Team',
        'label': 1
    },
    {
        'content': 'Subject: Educational Grant Application Status\n\nThere has been an update to your educational grant application. Please review the status here: https://edu-grants-status.org/check\n\nGrants Administration Office',
        'label': 1
    },
    {
        'content': 'Subject: Civic Learning Week Events You Don\'t Want to Miss\n\nJoin us for Civic Learning Week. View our schedule of events and register here: https://civic-learning-events.com/schedule\n\nCivic Learning Initiative',
        'label': 1
    }
]

# Convert to DataFrame
educational_phishing_df = pd.DataFrame(educational_phishing)

# Save to CSV
educational_phishing_df.to_csv('data/educational_phishing_examples.csv', index=False)

print(f"Created {len(educational_phishing)} educational phishing examples")
print(f"Saved to data/educational_phishing_examples.csv")

# Display the first few examples
print("\nExample content:")
for i, row in educational_phishing_df.head(3).iterrows():
    print(f"\n--- Example {i+1} ---")
    print(row['content'][:150] + "..." if len(row['content']) > 150 else row['content'])
    print(f"Label: {row['label']} (phishing)")