from setuptools import find_packages, setup


setup(
    name="see",
    version="0.0.1",
    description="Safe exploration algorithms",
    packages=find_packages(),
    include_package_data=True,
    install_requires=[
        "gymnasium",
        "matplotlib",
        "numpy",
    ],
    python_requires=">=3.9",
)
