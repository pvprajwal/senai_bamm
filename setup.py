from setuptools import setup, find_packages

setup(
    name="senai_bamm",
    version="0.1.0",
    description="Extension of PyBaMM for advanced battery modelling, developed by SENAI Lab @ IIT Madras",
    long_description=open('README.md').read(),
    long_description_content_type='text/markdown',
    author="Parasa V Prajwal",
    url="https://github.com/pvprajwal/senai_bamm",
    packages=find_packages(), 
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: BSD License",
        "Operating System :: OS Independent",
    ],
    python_requires='>=3.7',
    install_requires=[
        "pybamm>=22.0",  
        "numpy",
        "pandas",
        "matplotlib",
        "torch",
        "joblib",
        "scikit-learn"
    ],
)
