"""
Synthetic ServiceNow Incident Dataset Generator

Generates realistic incident data with configurable count.
Usage: python data_generator.py --count 50000
"""

import argparse
import csv
import random
import logging
import sys
from datetime import datetime, timedelta
from faker import Faker

# Configure logging with UTF-8 encoding
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
for handler in logging.root.handlers:
    handler.setStream(sys.stdout)
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')

logger = logging.getLogger(__name__)

fake = Faker()


# Configuration
CATEGORIES = {
    "Network": ["VPN Connection", "DNS Resolution", "Firewall", "Load Balancer", "Routing"],
    "Database": ["Connection Timeout", "Query Performance", "Replication Lag", "Deadlock", "Connection Pool"],
    "Authentication": ["Login Failure", "SSO Issues", "Token Expiration", "MFA Problems", "Session Timeout"],
    "Application": ["Memory Leak", "CPU Spike", "API Timeout", "Null Pointer", "Configuration Error"],
    "Deployment": ["Build Failure", "Rollback Required", "Container Crash", "Service Unavailable", "Version Mismatch"]
}

SERVICES = [
    "Payment Gateway", "User Authentication Service", "Order Management System",
    "Inventory Service", "Analytics Platform", "Email Service", "Notification Service",
    "Content Delivery Network", "Search Service", "Recommendation Engine",
    "Mobile API", "Admin Dashboard", "Customer Portal", "Reporting Service"
]

ASSIGNMENT_GROUPS = ["DevOps", "DBA", "AppSupport", "NetOps"]

PRIORITIES = ["P1", "P2", "P3", "P4"]
PRIORITY_WEIGHTS = [10, 20, 40, 30]  # P1: 10%, P2: 20%, P3: 40%, P4: 30%


def generate_incident_description(category, subcategory):
    """Generate realistic incident descriptions based on category"""
    
    templates = {
        "Network": [
            f"Users experiencing intermittent {subcategory.lower()} issues in production environment",
            f"{subcategory} failure affecting {random.choice(SERVICES)}",
            f"Critical {subcategory.lower()} error causing service degradation",
            f"Multiple reports of {subcategory.lower()} problems across regions"
        ],
        "Database": [
            f"Database experiencing {subcategory.lower()} on primary instance",
            f"{subcategory} detected in production database cluster",
            f"Performance degradation due to {subcategory.lower()} in main DB",
            f"Critical alert: {subcategory.lower()} impacting transactions"
        ],
        "Authentication": [
            f"Users unable to access system due to {subcategory.lower()}",
            f"{subcategory} affecting multiple user accounts",
            f"Authentication service showing {subcategory.lower()} errors",
            f"Login attempts failing with {subcategory.lower()}"
        ],
        "Application": [
            f"Application throwing {subcategory.lower()} in production",
            f"{subcategory} detected in {random.choice(SERVICES)}",
            f"Service experiencing {subcategory.lower()} under load",
            f"Critical {subcategory.lower()} affecting user transactions"
        ],
        "Deployment": [
            f"Deployment failed with {subcategory.lower()}",
            f"{subcategory} during production release",
            f"Service deployment showing {subcategory.lower()} errors",
            f"Post-deployment {subcategory.lower()} detected in environment"
        ]
    }
    
    return random.choice(templates[category])


def generate_detailed_description(category, subcategory, service):
    """Generate detailed technical description"""
    
    details = {
        "Network": [
            f"Network monitoring detected {subcategory.lower()} at {fake.ipv4()}. ",
            f"Traffic analysis shows packet loss of {random.randint(5, 30)}%. ",
            f"Affecting {random.randint(100, 5000)} concurrent users. ",
            f"Last working state: {fake.date_time_between(start_date='-7d', end_date='now')}. ",
            f"Error logs indicate timeout after {random.randint(30, 300)} seconds."
        ],
        "Database": [
            f"Database instance {fake.hostname()} showing {subcategory.lower()}. ",
            f"Query execution time increased to {random.randint(5, 60)} seconds. ",
            f"Connection pool utilization at {random.randint(85, 100)}%. ",
            f"Transaction rollback rate: {random.randint(10, 50)}%. ",
            f"Affecting {random.choice(['read', 'write', 'both'])} operations."
        ],
        "Authentication": [
            f"Authentication service {service} returning {subcategory.lower()} errors. ",
            f"Failed login attempts: {random.randint(50, 500)} in last hour. ",
            f"Token validation failing at {fake.url()}. ",
            f"Affected user count: {random.randint(10, 1000)}. ",
            f"Error code: AUTH_{random.randint(1000, 9999)}."
        ],
        "Application": [
            f"Application {service} experiencing {subcategory.lower()}. ",
            f"Memory usage at {random.randint(80, 99)}% on instance {fake.hostname()}. ",
            f"Thread pool exhausted with {random.randint(100, 500)} pending requests. ",
            f"Response time degraded to {random.randint(5, 30)} seconds. ",
            f"Error rate spiked to {random.randint(10, 50)}%."
        ],
        "Deployment": [
            f"Deployment pipeline failed at {subcategory} stage. ",
            f"Build version {fake.sha1()[:8]} rolled back. ",
            f"Container health checks failing on {random.randint(2, 10)} nodes. ",
            f"Service {service} unable to start after deployment. ",
            f"Configuration mismatch detected in production environment."
        ]
    }
    
    return "".join(random.sample(details[category], k=random.randint(3, 5)))


def generate_resolution_notes(category, subcategory):
    """Generate resolution notes"""
    
    resolutions = {
        "Network": [
            f"Restarted network service on affected nodes. Cleared {subcategory.lower()} cache. ",
            f"Updated routing tables and flushed DNS cache. ",
            f"Increased timeout threshold and connection pool size. ",
            f"Coordinated with network team to resolve {subcategory.lower()}."
        ],
        "Database": [
            f"Optimized slow queries and rebuilt indexes. ",
            f"Increased connection pool size from {random.randint(50, 100)} to {random.randint(150, 300)}. ",
            f"Killed long-running queries causing {subcategory.lower()}. ",
            f"Applied database patch and restarted replica nodes."
        ],
        "Authentication": [
            f"Refreshed authentication tokens and cleared session cache. ",
            f"Redeployed authentication service with updated configuration. ",
            f"Reset user sessions and validated SSO integration. ",
            f"Applied hotfix for {subcategory.lower()} in auth module."
        ],
        "Application": [
            f"Restarted application instances and cleared memory leaks. ",
            f"Deployed code fix for {subcategory.lower()} bug. ",
            f"Increased heap size and optimized garbage collection. ",
            f"Rolled back to previous stable version."
        ],
        "Deployment": [
            f"Corrected deployment configuration and redeployed. ",
            f"Fixed {subcategory.lower()} in CI/CD pipeline. ",
            f"Updated container orchestration settings. ",
            f"Rolled back to last known good deployment."
        ]
    }
    
    return "".join(random.sample(resolutions[category], k=random.randint(2, 3)))


def generate_root_cause(category, subcategory):
    """Generate root cause analysis"""
    
    root_causes = {
        "Network": [
            f"Network hardware failure in data center. {subcategory} caused by faulty switch.",
            f"Misconfigured firewall rules blocking legitimate traffic.",
            f"ISP routing issue causing packet loss and {subcategory.lower()}.",
            f"DDoS attack triggering network protection mechanisms."
        ],
        "Database": [
            f"Missing database index on frequently queried table causing {subcategory.lower()}.",
            f"Database connection pool exhausted due to leak in application code.",
            f"Disk I/O bottleneck on primary database server.",
            f"Unoptimized query with full table scan causing performance degradation."
        ],
        "Authentication": [
            f"Expired SSL certificate causing {subcategory.lower()}.",
            f"Authentication service configuration mismatch after recent update.",
            f"Identity provider experiencing outage affecting SSO.",
            f"Session token TTL set too low causing frequent {subcategory.lower()}."
        ],
        "Application": [
            f"Memory leak in version {fake.sha1()[:8]} causing {subcategory}.",
            f"Unhandled exception in error handling code causing cascading failures.",
            f"Third-party API rate limiting triggering {subcategory.lower()}.",
            f"Race condition in concurrent request handling."
        ],
        "Deployment": [
            f"Missing environment variable in deployment configuration.",
            f"Incompatible library version causing {subcategory}.",
            f"Database migration script failed during deployment.",
            f"Container image tag mismatch between staging and production."
        ]
    }
    
    return random.choice(root_causes[category])


def generate_incidents(count):
    """Generate synthetic incidents"""
    
    incidents = []
    start_date = datetime.now() - timedelta(days=365)
    
    for i in range(1, count + 1):
        # Select category and subcategory
        category = random.choice(list(CATEGORIES.keys()))
        subcategory = random.choice(CATEGORIES[category])
        
        # Select other attributes
        service = random.choice(SERVICES)
        priority = random.choices(PRIORITIES, weights=PRIORITY_WEIGHTS)[0]
        assignment_group = random.choice(ASSIGNMENT_GROUPS)
        
        # Generate dates
        created_date = start_date + timedelta(days=random.randint(0, 365))
        resolution_time = timedelta(hours=random.randint(1, 72))
        resolved_date = created_date + resolution_time
        
        # Generate descriptions
        short_desc = generate_incident_description(category, subcategory)
        detailed_desc = generate_detailed_description(category, subcategory, service)
        resolution = generate_resolution_notes(category, subcategory)
        root_cause = generate_root_cause(category, subcategory)
        
        incident = {
            "incident_id": f"INC{str(i).zfill(7)}",
            "short_description": short_desc,
            "detailed_description": detailed_desc,
            "category": category,
            "subcategory": subcategory,
            "service_name": service,
            "priority": priority,
            "assignment_group": assignment_group,
            "resolution_notes": resolution,
            "root_cause": root_cause,
            "created_date": created_date.strftime("%Y-%m-%d %H:%M:%S"),
            "resolved_date": resolved_date.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        incidents.append(incident)
        
        # Progress indicator
        if i % 10000 == 0:
            logger.info(f"Generated {i:,} incidents...")
    
    return incidents


def save_to_csv(incidents, filename):
    """Save incidents to CSV file"""
    
    fieldnames = [
        "incident_id", "short_description", "detailed_description",
        "category", "subcategory", "service_name", "priority",
        "assignment_group", "resolution_notes", "root_cause",
        "created_date", "resolved_date"
    ]
    
    with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(incidents)
    
    logger.info(f"\n✅ Successfully saved {len(incidents):,} incidents to {filename}")


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic ServiceNow incidents")
    parser.add_argument(
        "--count",
        type=int,
        default=50000,
        help="Number of incidents to generate (default: 50000)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="data/synthetic_incidents.csv",
        help="Output CSV file path (default: data/synthetic_incidents.csv)"
    )
    
    args = parser.parse_args()
    
    logger.info(f"🚀 Generating {args.count:,} synthetic incidents...")
    logger.info(f"📊 Categories: {len(CATEGORIES)}")
    logger.info(f"🔧 Services: {len(SERVICES)}")
    logger.info(f"👥 Assignment Groups: {len(ASSIGNMENT_GROUPS)}")
    logger.info("")
    
    incidents = generate_incidents(args.count)
    save_to_csv(incidents, args.output)
    
    # Print statistics
    logger.info("\n📈 Dataset Statistics:")
    logger.info(f"   Total Incidents: {len(incidents):,}")
    
    priority_counts = {}
    category_counts = {}
    
    for inc in incidents:
        priority_counts[inc['priority']] = priority_counts.get(inc['priority'], 0) + 1
        category_counts[inc['category']] = category_counts.get(inc['category'], 0) + 1
    
    logger.info("\n   Priority Distribution:")
    for priority in PRIORITIES:
        count = priority_counts.get(priority, 0)
        percentage = (count / len(incidents)) * 100
        logger.info(f"      {priority}: {count:,} ({percentage:.1f}%)")
    
    logger.info("\n   Category Distribution:")
    for category, count in sorted(category_counts.items()):
        percentage = (count / len(incidents)) * 100
        logger.info(f"      {category}: {count:,} ({percentage:.1f}%)")


if __name__ == "__main__":
    main()
