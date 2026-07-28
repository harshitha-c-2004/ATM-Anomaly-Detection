import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

# Email configuration
EMAIL_CONFIG = {
    'smtp_server': 'smtp.gmail.com',
    'smtp_port': 587,
    'email': 'bookswisesage@gmail.com',
    'password': 'bivkblevyuattedr'
}

def send_anomaly_email(user_email):
    """Send email notification when anomaly is detected in live stream"""
    try:
        # Create message
        msg = MIMEMultipart()
        msg['From'] = EMAIL_CONFIG['email']
        msg['To'] = user_email
        msg['Subject'] = "ATM Anomaly Detected - Live Stream Alert"
        
        body = f"""\
Dear User,

An anomaly has been detected in the ATM live stream at this time.
Please review the system immediately.

This is an automated message from the ATM Anomaly Detection System.
"""
        
        msg.attach(MIMEText(body, 'plain'))
        
        # Create SMTP session
        server = smtplib.SMTP(EMAIL_CONFIG['smtp_server'], EMAIL_CONFIG['smtp_port'])
        server.starttls()  # Enable security
        server.login(EMAIL_CONFIG['email'], EMAIL_CONFIG['password'])
        
        # Send email
        text = msg.as_string()
        server.sendmail(EMAIL_CONFIG['email'], user_email, text)
        server.quit()
        
        print(f"Anomaly email sent to {user_email}")
        return True
    except Exception as e:
        print(f"Error sending email: {e}")
        return False

if __name__ == "__main__":
    # Test the email functionality
    # Replace with a valid email address for testing
    test_email = "bookswisesage@gmail.com"
    print(f"Sending test email to: {test_email}")
    if send_anomaly_email(test_email):
        print("Test email sent successfully!")
    else:
        print("Failed to send test email.")