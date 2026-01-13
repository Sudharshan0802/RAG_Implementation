"""
Email Sender Module
Handles sending responses via email
"""

import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
import os
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EmailSender:
    """Handles email sending functionality"""
    
    def __init__(
        self,
        smtp_server: str = None,
        smtp_port: int = None,
        sender_email: str = None,
        sender_password: str = None,
        receiver_email: str = None
    ):
        """
        Initialize email sender
        
        Args:
            smtp_server (str): SMTP server address
            smtp_port (int): SMTP port
            sender_email (str): Sender email address
            sender_password (str): Sender email password
            receiver_email (str): Receiver email address
        """
        self.smtp_server = smtp_server or os.getenv('SMTP_SERVER', 'smtp.gmail.com')
        self.smtp_port = smtp_port or int(os.getenv('SMTP_PORT', '587'))
        self.sender_email = sender_email or os.getenv('EMAIL_SENDER')
        self.sender_password = sender_password or os.getenv('EMAIL_PASSWORD')
        self.receiver_email = receiver_email or os.getenv('EMAIL_RECEIVER')
        
        # Validate configuration
        if not all([self.sender_email, self.sender_password, self.receiver_email]):
            logger.warning("Email configuration incomplete. Some features may not work.")
        else:
            logger.info("Email sender initialized successfully")
    
    def send_response_email(
        self,
        query: str,
        response: str,
        method: str = "RAG",
        similarity_score: float = None
    ) -> bool:
        """
        Send response via email
        
        Args:
            query (str): Original user query
            response (str): Generated response
            method (str): Method used to generate response (RAG or Fallback)
            similarity_score (float): Similarity score if using RAG
            
        Returns:
            bool: True if email sent successfully, False otherwise
        """
        try:
            # Create message
            message = MIMEMultipart("alternative")
            message["Subject"] = f"RAG System Response - {method}"
            message["From"] = self.sender_email
            message["To"] = self.receiver_email
            
            # Create email body
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            text_content = f"""
RAG System Response
{'='*60}

Timestamp: {timestamp}
Response Method: {method}
{f'Similarity Score: {similarity_score:.4f}' if similarity_score else ''}

Query:
{query}

Response:
{response}

{'='*60}
This is an automated response from the RAG system.
            """
            
            html_content = f"""
<html>
  <body style="font-family: Arial, sans-serif; line-height: 1.6; color: #333;">
    <div style="max-width: 800px; margin: 0 auto; padding: 20px;">
      <h2 style="color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 10px;">
        RAG System Response
      </h2>
      
      <div style="background-color: #f8f9fa; padding: 15px; border-radius: 5px; margin: 20px 0;">
        <p><strong>Timestamp:</strong> {timestamp}</p>
        <p><strong>Response Method:</strong> <span style="color: {'#27ae60' if method == 'RAG' else '#e74c3c'};">{method}</span></p>
        {f'<p><strong>Similarity Score:</strong> {similarity_score:.4f}</p>' if similarity_score else ''}
      </div>
      
      <div style="margin: 20px 0;">
        <h3 style="color: #2c3e50;">Query:</h3>
        <p style="background-color: #e8f4f8; padding: 15px; border-left: 4px solid #3498db; border-radius: 3px;">
          {query}
        </p>
      </div>
      
      <div style="margin: 20px 0;">
        <h3 style="color: #2c3e50;">Response:</h3>
        <p style="background-color: #e8f5e9; padding: 15px; border-left: 4px solid #27ae60; border-radius: 3px;">
          {response.replace(chr(10), '<br>')}
        </p>
      </div>
      
      <hr style="border: none; border-top: 1px solid #ddd; margin: 30px 0;">
      
      <p style="color: #7f8c8d; font-size: 12px; text-align: center;">
        This is an automated response from the RAG system.
      </p>
    </div>
  </body>
</html>
            """
            
            # Attach both plain text and HTML versions
            part1 = MIMEText(text_content, "plain")
            part2 = MIMEText(html_content, "html")
            message.attach(part1)
            message.attach(part2)
            
            # Send email
            logger.info(f"Sending email to {self.receiver_email}")
            with smtplib.SMTP(self.smtp_server, self.smtp_port) as server:
                server.starttls()
                server.login(self.sender_email, self.sender_password)
                server.sendmail(
                    self.sender_email,
                    self.receiver_email,
                    message.as_string()
                )
            
            logger.info("Email sent successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error sending email: {e}")
            return False
    
    def send_error_email(self, error_message: str) -> bool:
        """
        Send error notification email
        
        Args:
            error_message (str): Error message to send
            
        Returns:
            bool: True if email sent successfully, False otherwise
        """
        try:
            message = MIMEMultipart("alternative")
            message["Subject"] = "RAG System Error"
            message["From"] = self.sender_email
            message["To"] = self.receiver_email
            
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            text_content = f"""
RAG System Error
{'='*60}

Timestamp: {timestamp}

Error:
{error_message}

{'='*60}
Please check the system logs for more details.
            """
            
            html_content = f"""
<html>
  <body style="font-family: Arial, sans-serif;">
    <div style="max-width: 800px; margin: 0 auto; padding: 20px;">
      <h2 style="color: #e74c3c;">RAG System Error</h2>
      <p><strong>Timestamp:</strong> {timestamp}</p>
      <div style="background-color: #fee; padding: 15px; border-left: 4px solid #e74c3c;">
        <p><strong>Error:</strong></p>
        <p>{error_message}</p>
      </div>
      <p style="color: #7f8c8d; font-size: 12px;">
        Please check the system logs for more details.
      </p>
    </div>
  </body>
</html>
            """
            
            part1 = MIMEText(text_content, "plain")
            part2 = MIMEText(html_content, "html")
            message.attach(part1)
            message.attach(part2)
            
            with smtplib.SMTP(self.smtp_server, self.smtp_port) as server:
                server.starttls()
                server.login(self.sender_email, self.sender_password)
                server.sendmail(
                    self.sender_email,
                    self.receiver_email,
                    message.as_string()
                )
            
            logger.info("Error email sent successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error sending error email: {e}")
            return False


if __name__ == "__main__":
    # Test email sender
    from dotenv import load_dotenv
    load_dotenv()
    
    sender = EmailSender()
    
    # Test sending response email
    success = sender.send_response_email(
        query="What is machine learning?",
        response="Machine learning is a subset of AI...",
        method="RAG",
        similarity_score=0.85
    )
    
    print(f"Email sent: {success}")